#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com
"""
verify_xeiron.py -- standalone integrity and signature check for XEIRON .xeiron files.

It needs only Python 3.8+ and the 'cryptography' package. It does not need the XEIRON code, PyTorch or a GPU,
it never modifies any file and it never connects to the network.

    python -I verify_xeiron.py                     # every .xeiron in this folder and its subfolders
    python -I verify_xeiron.py FILE_OR_FOLDER ...  # only these

For each file it checks:
  1. header     XEIRON 1.x layout, with all reserved and padding bytes set to zero
  2. index      SHA-256 of the index equals the one stored in the header
  3. weights    SHA-256 of the data equals the one declared inside the index, and the size matches
  4. signature  Ed25519 signature over the index hash, made with the official xeiron key
  5. name       the file name matches the model and variant written inside the signed index

For every file that passes, it also prints its model card, read from the SIGNED index (base model, license,
quantization, authorship, provenance and hashes). Everything shown is saved to verification_report.txt, next to
this script (or in the current folder if that one is read-only). The report itself is not signed.

Exit code: 0 = every file passed, 1 = at least one file failed, 2 = the check could not run.

This script is distributed on GitHub (https://github.com/Aishor/xeiron); the models are distributed on
HuggingFace (https://huggingface.co/xeiron). Get the script from GitHub only, then point it at the
folder where you downloaded the models.
"""
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

OFFICIAL_PUBLIC_KEY = "eea050f4701fc3b210aecaa292414d1ae1cb8208c4a21ac0086208cdc120b948"

MAGIC = b"XEIRON\x00\x00"
HEADER_SIZE = 256
ALIGNMENT = 4096
MAX_INDEX_BYTES = 256 * 1024 * 1024
CHUNK = 16 * 1024 * 1024


class CheckError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise CheckError(message)


def load_ed25519():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        print("ERROR: the 'cryptography' package is required to check signatures. Install it with:")
        print(f'    "{sys.executable}" -m pip install cryptography')
        sys.exit(2)
    return Ed25519PublicKey, InvalidSignature


def hash_payload(handle, total, label):
    digest = hashlib.sha256()
    done = 0
    last = 0.0
    interactive = sys.stdout.isatty()
    while True:
        block = handle.read(CHUNK)
        if not block:
            break
        digest.update(block)
        done += len(block)
        if interactive and time.time() - last > 0.5:
            last = time.time()
            print(f"\r  {label}: hashing {100 * done / max(total, 1):5.1f} %", end="", flush=True)
    if interactive:
        print("\r" + " " * 79 + "\r", end="", flush=True)
    return digest.hexdigest(), done


def verify_file(path, public_key_hex=OFFICIAL_PUBLIC_KEY):
    """Return the signed index of a file that passes every check; raise CheckError otherwise."""
    Ed25519PublicKey, InvalidSignature = load_ed25519()
    size = path.stat().st_size
    with open(path, "rb") as handle:
        # 1. header
        header = handle.read(HEADER_SIZE)
        require(len(header) == HEADER_SIZE and header[:8] == MAGIC, "not a XEIRON 1.x file")
        major = struct.unpack("<H", header[8:10])[0]
        require(major == 1, f"unsupported format major version {major}")
        require(not any(header[14:16]) and not any(header[192:256]), "reserved header bytes are not zero")
        index_len, data_offset = struct.unpack("<QQ", header[16:32])
        require(0 < index_len <= MAX_INDEX_BYTES, "invalid index length")
        require(data_offset % ALIGNMENT == 0 and HEADER_SIZE + index_len <= data_offset <= size, "invalid data offset")
        require(data_offset - (HEADER_SIZE + index_len) < ALIGNMENT, "unexpected gap between index and data")
        stored_hash = header[32:96]
        signature = header[96:160]
        file_key = header[160:192]

        # 2. index
        index_bytes = handle.read(index_len)
        require(len(index_bytes) == index_len, "file is truncated inside the index")
        index_digest = hashlib.sha256(index_bytes).digest()
        require(index_digest.hex().encode("ascii") == stored_hash, "INDEX HASH MISMATCH: the index was modified")
        require(not any(handle.read(data_offset - HEADER_SIZE - index_len)), "padding bytes are not zero")

        # 4. signature (checked before hashing the weights: it is instantaneous)
        require(any(signature) and any(file_key), "the file is NOT SIGNED")
        require(file_key.hex() == public_key_hex.lower(),
                f"signed with a DIFFERENT KEY, not the official xeiron key: {file_key.hex()}")
        try:
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex)).verify(signature, index_digest)
        except InvalidSignature:
            raise CheckError("INVALID SIGNATURE")

        try:
            index = json.loads(index_bytes.decode("utf-8"))
            payload_hash = index["integridad"]["payload_sha256"]
            payload_len = int(index["integridad"]["payload_bytes"])
        except (ValueError, KeyError, TypeError):
            raise CheckError("the signed index cannot be read")

        # 3. weights
        require(size - data_offset == payload_len,
                f"size mismatch: expected {data_offset + payload_len} bytes, found {size} (incomplete download?)")
        digest, read_len = hash_payload(handle, payload_len, path.name)
        require(read_len == payload_len and digest == payload_hash, "DATA HASH MISMATCH: the weights are corrupt or modified")

    # 5. name
    expected = f"{index.get('modelo', {}).get('nombre')}-{index.get('cuantizacion', {}).get('variante')}.xeiron"
    require(path.name == expected, f"file name does not match its signed content (should be {expected})")
    index["_check"] = {"size": size, "index_sha256": index_digest.hex(), "signature": signature.hex(), "key": file_key.hex()}
    return index


def clean(value):
    """One printable line: text taken from a file must not forge report lines or send terminal control codes."""
    return " ".join("".join(c if c.isprintable() else " " for c in str(value)).split())


def is_passthrough(entry):
    return bool(entry.get("is_passthrough")) or entry.get("quant_fmt") == "passthrough"


def model_card(index):
    """Text lines describing a verified file: only data covered by the signature, plus the check results."""
    model = index.get("modelo", {})
    source = model.get("fuente", {})
    quant, author = index.get("cuantizacion", {}), index.get("autoria", {})
    origin, fmt, check = index.get("procedencia", {}), index.get("formato", {}), index["_check"]
    entries = index.get("entries", {})
    lines = []

    def section(title, rows):
        rows = [(k, v) for k, v in rows if v not in (None, "", [], {})]
        if rows:
            lines.append(f"    {title}")
            lines.extend(f"      {k:<18} {clean(v)}" for k, v in rows)

    parameters = model.get("parametros")
    license_text = source.get("licencia_texto")
    section("MODEL", [("name", model.get("nombre")), ("architecture", model.get("arquitectura")),
                      ("parameters", f"{parameters:,}" if isinstance(parameters, int) else parameters),
                      ("base model", source.get("repo")), ("base revision", source.get("revision")),
                      ("base license", source.get("licencia")),
                      ("license text", f"embedded in the file ({len(license_text):,} characters)"
                       if license_text else "not embedded")])
    per_bits = {}
    for entry in entries.values():
        if not is_passthrough(entry):
            per_bits[str(entry.get("bits"))] = per_bits.get(str(entry.get("bits")), 0) + 1
    section("QUANTIZATION", [("family", quant.get("familia")), ("variant", quant.get("variante")),
                             ("mean bits/weight", quant.get("bpw_medio")), ("recipe", quant.get("receta")),
                             ("block size", quant.get("block_size")), ("tensors", len(entries)),
                             ("kept in bf16", sum(1 for e in entries.values() if is_passthrough(e))),
                             ("tensors per bits", ", ".join(f"{b}b: {n}" for b, n in sorted(per_bits.items())))])
    section("AUTHORSHIP", [("author", author.get("autor")), ("contact", author.get("contacto")),
                           ("release", author.get("version_publicacion")), ("license", author.get("licencia")),
                           ("description", author.get("descripcion")), ("note", author.get("nota"))]
            + [("url", u) for u in author.get("url", [])])
    section("PROVENANCE", [("tool", origin.get("herramienta")), ("forged on", origin.get("fecha")),
                           ("commit", origin.get("commit")), ("commit note", origin.get("commit_nota")),
                           ("command", " ".join(map(str, origin.get("argv", []))))]
            + [("migration", f"{m.get('fecha')} -- {m.get('nota', '')}") for m in origin.get("migraciones", [])])
    if origin.get("fuente"):
        lines.append("    SOURCE WEIGHTS (base model files used to forge this one)")
        for item in origin["fuente"]:
            lines.append(f"      {clean(item.get('fichero'))}  ({clean(item.get('bytes'))} bytes)")
            if item.get("sha256"):
                lines.append(f"        sha256 {clean(item['sha256'])}")
    configs = index.get("arch", {}).get("custom", {}).get("config_files", {})
    section("FILE", [("format", f"XEIRON {fmt.get('version')}"), ("size", f"{check['size']:,} bytes"),
                     ("requires", ", ".join(fmt.get("required_features", []))),
                     ("embedded config", ", ".join(sorted(configs))),
                     ("index sha256", check["index_sha256"]),
                     ("data sha256", index["integridad"]["payload_sha256"])])
    section("SIGNATURE", [("status", "VALID (Ed25519, official xeiron key)"), ("public key", check["key"]),
                          ("signature", check["signature"])])
    return lines


def save_report(lines):
    """Write the report next to this script, or in the current folder if that one is read-only."""
    for folder in (Path(__file__).resolve().parent, Path.cwd()):
        path = folder / "verification_report.txt"
        try:
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return path
        except OSError:
            continue
    return None


def find_files(targets):
    files = []
    for target in targets:
        if target.is_dir():
            files += [p for p in target.rglob("*.xeiron")
                      if p.is_file() and not any(part.startswith(".") for part in p.relative_to(target).parts)]
        elif target.is_file():
            files.append(target)
        else:
            print(f"ERROR: not found: {target}")
            sys.exit(2)
    return sorted(set(files))


def main(argv):
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    load_ed25519()
    targets = [Path(a) for a in argv] or [Path(__file__).resolve().parent]
    files = find_files(targets)
    if not files:
        print("ERROR: no .xeiron files found. Pass the folder with your models: verify_xeiron <folder> (on Windows you can also drag the folder onto verify_xeiron.bat).")
        return 2

    report = []

    def say(line=""):
        # the console may not support every character; the report file keeps the original text
        encoding = sys.stdout.encoding or "utf-8"
        print(line.encode(encoding, "replace").decode(encoding), flush=True)
        report.append(line)

    say("XEIRON .xeiron verification report")
    say(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S %z')}")
    say(f"Official xeiron public key:\n  {OFFICIAL_PUBLIC_KEY}")
    say("Compare it with the one published at https://github.com/Aishor/xeiron\n")
    say(f"Checking {len(files)} file(s). Large files take a while.\n")
    passed, failed = [], []
    complete = False
    try:
        for number, path in enumerate(files, 1):
            try:
                card = model_card(verify_file(path))
            except Exception as error:  # anything unreadable or unexpected is a failure, never a pass
                failed.append(path.name)
                say(f"[{number}/{len(files)}] FAIL  {clean(path.name)}\n        {clean(error)}\n")
                continue
            passed.append(path.name)
            say(f"[{number}/{len(files)}] OK    {clean(path.name)}")
            for line in card:
                say(line)
            say()
        complete = True
    finally:
        say("=" * 78)
        say(f"Passed: {len(passed)}   Failed: {len(failed)}   Total: {len(files)}")
        for name in passed:
            say(f"  OK    {clean(name)}")
        for name in failed:
            say(f"  FAIL  {clean(name)}")
        if not complete:
            say("RESULT: INCOMPLETE -- the check was interrupted.")
        elif failed:
            say(f"RESULT: FAILED -- {len(failed)} of {len(files)} file(s) did not pass.")
            say("Do not use them. Download them again from the official repository.")
        else:
            say(f"RESULT: OK -- {len(files)} file(s) are intact and signed with the key shown above.")
            say("This checks the files that are present; compare the list with the repository to spot missing ones.")
            say("A valid signature proves origin and integrity. It does not measure image quality.")
        saved = save_report(report)
        print(f"\nReport saved to: {saved}" if saved else "\nWARNING: the report could not be saved.")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("\nInterrupted: the check is NOT complete.")
        sys.exit(2)
