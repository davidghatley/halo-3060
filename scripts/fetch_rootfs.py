#!/usr/bin/env python3
"""Stream the Halo image from ECR Public straight into a rootfs directory.

Why: this host's Docker data-root (/var/lib/docker) sits on a root disk with ~2 GB free, and
moving it needs sudo. So instead of `docker pull`, each layer blob is downloaded, its sha256 is
checked against the manifest, and it is unpacked in order (OCI whiteouts applied) into ROOT.
The rootfs is then run with bubblewrap (see run_in_rootfs.sh).

A small exclusion list skips files no training run reads (Nsight profilers, TensorRT, large static
libraries) to fit the free space; every skipped path and its size is logged to excluded.tsv.

usage: fetch_rootfs.py IMAGE_REF_TAG ROOT STATE_DIR
"""
import hashlib, json, os, shutil, stat, sys, tarfile, time, urllib.request

REPO = "whitecircle/halo"
TAG, ROOT, STATE = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
os.makedirs(ROOT, exist_ok=True); os.makedirs(STATE, exist_ok=True)
MIN_FREE = 3 * 1024**3

EXCL_SUBSTR = ("/nsight-compute", "/nsight-systems", "/nsight_compute", "/nsight_systems",
               "opt/tensorrt/", "dist-packages/tensorrt_libs/", "dist-packages/tensorrt/",
               "usr/share/doc/", "usr/share/man/",
               # added after layer 53 when free space ran low: NGC's PyTorch source tree (the image's torch is
               # the cu130 wheel in dist-packages) and the Nsight Systems CLI under the CUDA toolkit
               "/NsightSystems-cli", "opt/pytorch/pytorch/")
EXCL_PREFIX_BASENAME = ("libnvinfer",)  # TensorRT runtime libraries


def excluded(name, size):
    n = "/" + name
    if any(s in n for s in EXCL_SUBSTR):
        return True
    b = os.path.basename(name)
    if b.startswith(EXCL_PREFIX_BASENAME):
        return True
    if b.endswith(".a") and size > 5 * 1024**2:
        return True
    return False


def token():
    with urllib.request.urlopen(f"https://public.ecr.aws/token/?scope=repository:{REPO}:pull") as r:
        return json.load(r)["token"]


def get(url, accept=None):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token(),
                                               **({"Accept": accept} if accept else {})})
    return urllib.request.urlopen(req, timeout=120)


def resolve(rel, follow_last=False):
    """Join rel under ROOT, resolving symlinks in parent components inside ROOT (never escape)."""
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    cur = ROOT
    depth = 0
    i = 0
    while i < len(parts):
        p = parts[i]
        last = i == len(parts) - 1
        if p == "..":
            if cur != ROOT:
                cur = os.path.dirname(cur)
            i += 1
            continue
        nxt = os.path.join(cur, p)
        if os.path.islink(nxt) and (not last or follow_last):
            depth += 1
            if depth > 40:
                raise RuntimeError("symlink loop " + rel)
            tgt = os.readlink(nxt)
            rest = parts[i + 1:]
            if tgt.startswith("/"):
                cur = ROOT
                parts = [q for q in tgt.split("/") if q not in ("", ".")] + rest
            else:
                parts = [q for q in tgt.split("/") if q not in ("", ".")] + rest
            i = 0
            continue
        cur = nxt
        i += 1
    if not (cur == ROOT or cur.startswith(ROOT + "/")):
        raise RuntimeError("escape " + rel)
    return cur


def rm(path):
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.unlink(path)


class HashReader:
    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def read(self, k=-1):
        b = self.f.read(k)
        self.h.update(b); self.n += len(b)
        return b


def free():
    s = os.statvfs(ROOT)
    return s.f_bavail * s.f_frsize


def apply_layer(digest, size, excl_log):
    resp = get(f"https://public.ecr.aws/v2/{REPO}/blobs/{digest}")
    hr = HashReader(resp)
    written = skipped = 0
    deferred_links = []
    this_layer = set()  # opaque markers hide lower layers only, never entries of this layer
    with tarfile.open(fileobj=hr, mode="r|gz") as tf:
        for m in tf:
            name = m.name.lstrip("./").lstrip("/")
            if not name:
                continue
            d, b = os.path.split(name)
            if b == ".wh..wh..opq":
                tgt = resolve(d, follow_last=True) if d else ROOT
                if os.path.isdir(tgt):
                    for e in os.listdir(tgt):
                        if os.path.join(tgt, e) not in this_layer:
                            rm(os.path.join(tgt, e))
                continue
            if b.startswith(".wh."):
                rm(resolve(os.path.join(d, b[4:])))
                continue
            if excluded(name, m.size):
                excl_log.write(f"{digest[7:19]}\t{m.size}\t{name}\n")
                skipped += m.size
                continue
            dst = resolve(name)
            this_layer.add(dst)
            parent = os.path.dirname(dst)
            if not os.path.isdir(parent):
                if os.path.lexists(parent):
                    rm(parent)
                os.makedirs(parent, exist_ok=True)
            if m.isdir():
                if os.path.lexists(dst) and not os.path.isdir(dst):
                    rm(dst)
                os.makedirs(dst, exist_ok=True)
                os.chmod(dst, (m.mode & 0o7777) | 0o700)
            elif m.isfile():
                if os.path.lexists(dst):
                    rm(dst)
                src = tf.extractfile(m)
                with open(dst, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                os.chmod(dst, (m.mode & 0o7777) | 0o600)
                written += m.size
            elif m.issym():
                if os.path.lexists(dst):
                    rm(dst)
                os.symlink(m.linkname, dst)
            elif m.islnk():
                deferred_links.append((m.linkname.lstrip("./").lstrip("/"), dst))
            # device nodes / fifos are skipped (unprivileged; /dev is provided by bwrap)
            if free() < MIN_FREE:
                raise SystemExit(f"stopping: free space below {MIN_FREE>>30} GiB on {ROOT}")
    for target, dst in deferred_links:
        src = resolve(target)
        if os.path.lexists(dst):
            rm(dst)
        if os.path.exists(src):
            os.link(src, dst)
        else:
            excl_log.write(f"{digest[7:19]}\t0\tHARDLINK-SKIPPED {target} -> {dst}\n")
    rest = resp.read()
    while rest:
        hr.h.update(rest); hr.n += len(rest); rest = resp.read()
    got = "sha256:" + hr.h.hexdigest()
    if got != digest:
        raise SystemExit(f"digest mismatch for {digest}: got {got}")
    return written, skipped


def main():
    acc = "application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json"
    r = get(f"https://public.ecr.aws/v2/{REPO}/manifests/{TAG}", acc)
    mdig = r.headers.get("docker-content-digest")
    manifest = json.load(r)
    json.dump({"tag": TAG, "manifest_digest": mdig, "manifest": manifest},
              open(os.path.join(STATE, "manifest.json"), "w"), indent=1)
    done_path = os.path.join(STATE, "done_layers.txt")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    layers = manifest["layers"]
    print(f"{TAG} {mdig} layers={len(layers)} compressed={sum(l['size'] for l in layers)/1e9:.2f} GB", flush=True)
    with open(os.path.join(STATE, "excluded.tsv"), "a") as excl, open(os.path.join(STATE, "layers.tsv"), "a") as lt:
        for i, l in enumerate(layers):
            if l["digest"] in done:
                continue
            t0 = time.time()
            for attempt in range(4):
                try:
                    w, s = apply_layer(l["digest"], l["size"], excl)
                    break
                except (OSError, EOFError, tarfile.ReadError) as e:
                    print(f"layer {i} attempt {attempt} failed: {e!r}; retrying", flush=True)
                    time.sleep(10)
            else:
                raise SystemExit(f"layer {i} failed 4 times")
            dt = time.time() - t0
            lt.write(f"{i}\t{l['digest']}\t{l['size']}\t{w}\t{s}\t{dt:.0f}\n"); lt.flush()
            with open(done_path, "a") as f:
                f.write(l["digest"] + "\n")
            print(f"[{i+1}/{len(layers)}] {l['digest'][7:19]} gz={l['size']/1e6:.0f}MB wrote={w/1e6:.0f}MB "
                  f"skipped={s/1e6:.0f}MB {dt:.0f}s free={free()/1e9:.1f}GB", flush=True)
    print("DONE", flush=True)


main()
