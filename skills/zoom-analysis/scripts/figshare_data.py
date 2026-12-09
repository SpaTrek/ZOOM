#!/usr/bin/env python3
"""List public Figshare metadata and cache selected files with integrity checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


API = "https://api.figshare.com/v2/articles"


def open_url(url):
    if urlsplit(url).scheme != "https":
        raise ValueError("Use an HTTPS data endpoint.")
    request = Request(url, headers={"User-Agent": "ZOOM-agent-skill/1.0"})
    try:
        response = urlopen(request, timeout=30)
        if urlsplit(response.geturl()).scheme != "https":
            response.close()
            raise ValueError("The data endpoint redirected to a non-HTTPS URL.")
        return response
    except HTTPError as error:
        raise RuntimeError(
            f"HTTP {error.code} from {url}. Check the DOI landing page, another "
            "documented public source, or a local copy. This response does not "
            "establish global dataset unavailability."
        ) from error
    except URLError as error:
        raise RuntimeError(f"Could not access {url}: {error.reason}") from error


def get_metadata(article, version=None):
    def read(url):
        with open_url(url) as response:
            return json.load(response)

    if version is None:
        version = int(read(f"{API}/{article}")["version"])
    result = read(f"{API}/{article}/versions/{version}")
    if int(result["id"]) != article or int(result["version"]) != version:
        raise ValueError("The returned article/version does not match the request.")
    return result


def file_spec(record):
    name = record["name"]
    if (not isinstance(name, str) or not name or name in {".", ".."}
            or "/" in name or "\\" in name or "\0" in name):
        raise ValueError("Figshare filenames must be plain filenames, not paths.")
    size = record["size"]
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError(f"Invalid advertised byte size for {name}.")
    md5_field = "computed_md5"
    md5 = str(record.get("computed_md5") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{32}", md5):
        md5_field = "supplied_md5"
        md5 = str(record.get("supplied_md5") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{32}", md5):
        raise ValueError(f"{name} has no usable Figshare MD5; verify its source separately.")
    if urlsplit(record["download_url"]).scheme != "https":
        raise ValueError(f"{name} does not have an HTTPS download URL.")
    return name, size, md5, md5_field


def digests(path):
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            md5.update(chunk)
            sha256.update(chunk)
    return size, md5.hexdigest(), sha256.hexdigest()


def atomic_json(path, record):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".zoom-record-", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(record, handle, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def cache_file(record, metadata, output):
    name, expected_size, expected_md5, md5_field = file_spec(record)
    output.mkdir(parents=True, exist_ok=True)
    target = output / name
    lock = output / f".{name}.zoom-lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise RuntimeError(f"Download lock exists: {lock}. Check for an active transfer.") from error
    os.close(descriptor)
    temporary = None
    try:
        reused = target.exists()
        if target.is_symlink():
            raise ValueError(f"Cache destination is a symlink: {target}")
        if reused:
            size, md5, sha256 = digests(target)
            if size != expected_size or md5 != expected_md5:
                raise ValueError(f"Existing file differs from Figshare metadata; preserved: {target}")
        else:
            if shutil.disk_usage(output).free < expected_size:
                raise ValueError(f"Insufficient free disk space for {name}.")
            size = 0
            with tempfile.NamedTemporaryFile(dir=output, prefix=".zoom-download-",
                                             delete=False) as handle:
                temporary = Path(handle.name)
                with open_url(record["download_url"]) as response:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        size += len(chunk)
                        if size > expected_size:
                            raise ValueError(f"Download exceeds advertised size: {name}")
                        handle.write(chunk)
            size, md5, sha256 = digests(temporary)
            if size != expected_size or md5 != expected_md5:
                raise ValueError(f"Downloaded size/checksum differs from metadata: {name}")
            # An exclusive link also prevents replacing a file created by another writer.
            os.link(temporary, target)
        provenance = {
            "article": metadata["id"], "version": metadata["version"],
            "doi": metadata.get("doi"), "license": metadata.get("license"),
            "file_id": record["id"], "name": name, "source": record["download_url"],
            "size": size, "figshare_md5": md5, "figshare_md5_field": md5_field,
            "local_sha256": sha256, "reused": reused,
        }
        atomic_json(output / f"{name}.zoom-provenance.json", provenance)
        return provenance
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--article", type=int, required=True)
    parser.add_argument("--version", type=int)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true")
    selection.add_argument("--file", action="append", help="Exact filename; repeat to select several")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-bytes", type=int, help="Required cap on the total selected byte size")
    args = parser.parse_args(argv)
    try:
        if args.article < 1 or (args.version is not None and args.version < 1):
            raise ValueError("Article and version identifiers must be positive.")
        if args.file and (args.output_dir is None or args.max_bytes is None or args.max_bytes < 1):
            raise ValueError("Downloads require --output-dir and a positive --max-bytes budget.")
        metadata = get_metadata(args.article, args.version)
        if args.list:
            print(json.dumps({key: metadata.get(key) for key in
                              ("id", "title", "version", "doi", "license", "files")}, indent=2))
            return 0
        files = metadata["files"]
        by_name = {record["name"]: record for record in files}
        if len(by_name) != len(files):
            raise ValueError("Duplicate filenames in the article; select a distinct source/version.")
        missing = set(args.file) - set(by_name)
        if missing:
            raise ValueError(f"Filenames not present in this article version: {sorted(missing)}")
        selected = [by_name[name] for name in dict.fromkeys(args.file)]
        total = sum(file_spec(record)[1] for record in selected)
        if total > args.max_bytes:
            raise ValueError(f"Selected files total {total} bytes, exceeding --max-bytes {args.max_bytes}.")
        result = [cache_file(record, metadata, args.output_dir) for record in selected]
        print(json.dumps({"status": "downloaded_and_verified", "files": result}, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps({"status": "error", "message": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
