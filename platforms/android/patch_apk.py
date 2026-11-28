#!/usr/bin/env python3
"""Patch an ISA Android APK with Python/YAML-only changes (platforms/android/README.md, "Signing key").

  python patch_apk.py BASE.apk SRC_DIR OUT.apk --old-version 2.4.2 --new-version 2.5.0 \
      --old-code 102820402 --new-code 102820500 --keystore isa-debug.keystore --build-tools DIR \
      [--extra droid.py main.py isa.kv]

- assets/private.tar (gzip): every member that exists under SRC_DIR/isa_core (or an --extra file under
  SRC_DIR/platforms/android) is replaced with the source file; other members are copied unchanged.
- resources.arsc: p4a `private_version` (40-hex) -> sha1 of the new private.tar (same length, in place), so the
  app re-extracts its files on update.
- AndroidManifest.xml: versionName (UTF-16LE, same length required) and versionCode (int32 LE) replaced in place.
- v2.7.1 --add-dex FILE: appended as the next classesN.dex (multidex, API 21+ loads it); --boot-receiver CLASS:
  RECEIVE_BOOT_COMPLETED + <receiver CLASS exported> for BOOT_COMPLETED spliced into the binary manifest
  (axml_patch.py); verified with `aapt2 dump xmltree` and a re-parse.
- Re-zipped with each entry's original compression, zipalign -P 16 -f 4, apksigner v1+v2+v3 with the kept key.
- Verification: the signed APK's private.tar is gunzipped + untarred like the device does it and every replaced
  member is byte-compared with its source; versionName/versionCode re-read from the signed manifest.
"""
import argparse, gzip, hashlib, io, os, shutil, struct, subprocess, sys, tarfile, tempfile, zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--old-version", required=True); ap.add_argument("--new-version", required=True)
    ap.add_argument("--old-code", type=int, required=True); ap.add_argument("--new-code", type=int, required=True)
    ap.add_argument("--keystore", required=True); ap.add_argument("--build-tools", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--add-dex", default="")
    ap.add_argument("--boot-receiver", default="")
    a = ap.parse_args()
    if len(a.old_version) != len(a.new_version):
        sys.exit("versionName must keep its length (in-place patch of the binary manifest)")
    z = zipfile.ZipFile(a.base)

    # 1. private.tar
    raw = gzip.decompress(z.read("assets/private.tar"))
    tin = tarfile.open(fileobj=io.BytesIO(raw))
    buf = io.BytesIO()
    tout = tarfile.open(fileobj=buf, mode="w", format=tin.format)
    replaced, kept = [], 0
    for m in tin.getmembers():
        data = tin.extractfile(m).read() if m.isfile() else None
        src = None
        if m.isfile() and m.name.startswith("isa_core/"):
            src = os.path.join(a.src, "isa_core", m.name[len("isa_core/"):])
        elif m.isfile() and m.name in a.extra:
            src = os.path.join(a.src, "platforms", "android", m.name)
        if src and os.path.isfile(src):
            new = open(src, "rb").read()
            if new != data:
                replaced.append(m.name)
                data = new
                m.size = len(data)
            else:
                kept += 1
        elif m.isfile():
            kept += 1
        tout.addfile(m, io.BytesIO(data) if data is not None else None)
    tout.close()
    new_tar = buf.getvalue()
    new_gz = gzip.compress(new_tar, mtime=0)
    assert gzip.decompress(new_gz) == new_tar
    pv_new = hashlib.sha1(new_tar).hexdigest()
    print(f"private.tar: {len(replaced)} replaced {replaced}, {kept} unchanged members; private_version {pv_new}")

    # 2. resources.arsc private_version
    arsc = z.read("resources.arsc")
    import re
    hexes = set(re.findall(rb"[0-9a-f]{40}", arsc))
    assert len(hexes) == 1, hexes
    pv_old = hexes.pop()
    assert arsc.count(pv_old) == 1
    arsc = arsc.replace(pv_old, pv_new.encode())
    print(f"resources.arsc: private_version {pv_old.decode()} -> {pv_new}")

    # 3. manifest
    man = z.read("AndroidManifest.xml")
    ov, nv = a.old_version.encode("utf-16-le"), a.new_version.encode("utf-16-le")
    assert man.count(ov) == 1, man.count(ov)
    oc, nc = struct.pack("<I", a.old_code), struct.pack("<I", a.new_code)
    assert man.count(oc) == 1, man.count(oc)
    man = man.replace(ov, nv).replace(oc, nc)
    print(f"manifest: versionName {a.old_version} -> {a.new_version}, versionCode {a.old_code} -> {a.new_code}")
    if a.boot_receiver:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import axml_patch
        man = axml_patch.add_uses_permission(man, "android.permission.RECEIVE_BOOT_COMPLETED")
        man = axml_patch.add_receiver(man, a.boot_receiver, ["android.intent.action.BOOT_COMPLETED"])
        print(f"manifest: + RECEIVE_BOOT_COMPLETED, + receiver {a.boot_receiver} (BOOT_COMPLETED)")
    dex_name, dex_data = "", b""
    if a.add_dex:
        names = set(z.namelist())
        n = 2 if "classes2.dex" not in names else max(int(x[7:-4]) for x in names
                                                      if x.startswith("classes") and x.endswith(".dex") and x[7:-4].isdigit()) + 1
        dex_name, dex_data = f"classes{n}.dex", open(a.add_dex, "rb").read()
        assert dex_data[:4] == b"dex\n", "not a dex file"
        print(f"dex: + {dex_name} ({len(dex_data)} bytes)")

    # 4. re-zip
    tmp = tempfile.mkdtemp()
    unsigned = os.path.join(tmp, "unsigned.apk")
    aligned = os.path.join(tmp, "aligned.apk")
    with zipfile.ZipFile(unsigned, "w") as zo:
        for i in z.infolist():
            if i.filename.startswith("META-INF/") and i.filename.endswith((".SF", ".RSA", ".MF")):
                continue
            if i.filename == "assets/private.tar":
                data = new_gz
            elif i.filename == "resources.arsc":
                data = arsc
            elif i.filename == "AndroidManifest.xml":
                data = man
            else:
                data = z.read(i.filename)
            zi = zipfile.ZipInfo(i.filename, date_time=i.date_time)
            zi.compress_type = i.compress_type
            zi.external_attr = i.external_attr
            zo.writestr(zi, data)
            if dex_name and i.filename == "classes.dex":
                zd = zipfile.ZipInfo(dex_name, date_time=i.date_time)
                zd.compress_type, zd.external_attr = i.compress_type, i.external_attr
                zo.writestr(zd, dex_data)
    bt = a.build_tools
    subprocess.run([os.path.join(bt, "zipalign"), "-P", "16", "-f", "4", unsigned, aligned], check=True)
    subprocess.run([os.path.join(bt, "apksigner"), "sign", "--ks", a.keystore, "--ks-key-alias", "androiddebugkey",
                    "--ks-pass", "pass:android", "--key-pass", "pass:android", "--v1-signing-enabled", "true",
                    "--v2-signing-enabled", "true", "--v3-signing-enabled", "true", "--out", a.out, aligned], check=True)
    subprocess.run([os.path.join(bt, "apksigner"), "verify", "--verbose", "--print-certs", a.out], check=True)
    subprocess.run([os.path.join(bt, "zipalign"), "-c", "-P", "16", "4", a.out], check=True)

    # 5. verify like the device
    zs = zipfile.ZipFile(a.out)
    got = zs.read("assets/private.tar")
    assert got[:2] == b"\x1f\x8b", "private.tar is not gzip"
    tv = tarfile.open(fileobj=io.BytesIO(gzip.decompress(got)))
    names = tv.getnames()
    assert names == tin.getnames(), "member list changed"
    for m in tv.getmembers():
        if not m.isfile():
            continue
        src = (os.path.join(a.src, "isa_core", m.name[len("isa_core/"):]) if m.name.startswith("isa_core/")
               else os.path.join(a.src, "platforms", "android", m.name) if m.name in a.extra else None)
        if src and os.path.isfile(src):
            assert tv.extractfile(m).read() == open(src, "rb").read(), m.name
    man2 = zs.read("AndroidManifest.xml")
    assert man2.count(nv) == 1 and man2.count(nc) == 1
    if a.boot_receiver or a.add_dex:
        tree = subprocess.run([os.path.join(bt, "aapt2"), "dump", "xmltree", "--file", "AndroidManifest.xml", a.out],
                              check=True, capture_output=True, text=True).stdout
        if a.boot_receiver:
            assert '"android.permission.RECEIVE_BOOT_COMPLETED"' in tree, "permission missing (aapt2)"
            assert f'"{a.boot_receiver}"' in tree and "E: receiver" in tree, "receiver missing (aapt2)"
            assert '"android.intent.action.BOOT_COMPLETED"' in tree, "action missing (aapt2)"
            assert "exported(0x01010010)=true" in tree.split("E: receiver", 1)[1], "receiver not exported (aapt2)"
        if dex_name:
            assert zs.read(dex_name) == dex_data, dex_name
        print("verified manifest (aapt2 xmltree) and dex")
    assert zs.read("resources.arsc").count(pv_new.encode()) == 1
    unchanged = [i.filename for i in z.infolist() if i.filename.startswith("lib/")]
    for n in unchanged:
        assert zs.read(n) == z.read(n), n
    print(f"verified: {len(names)} members, versionName {a.new_version}, versionCode {a.new_code}, "
          f"{len(unchanged)} native libs byte-identical; sha256 {hashlib.sha256(open(a.out, 'rb').read()).hexdigest()}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
