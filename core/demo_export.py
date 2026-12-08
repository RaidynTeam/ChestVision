"""Only files emitted inside the current experiment are eligible for export."""
from zipfile import ZIP_STORED, ZipFile

EXTENSIONS = {".png", ".jpg", ".jpeg", ".json", ".csv"}


def artifacts(root):
    resolved_root = root.resolve()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if (path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(resolved_root)
                and "_preview" not in relative.parts and not path.name.startswith("worker-")
                and (path.suffix.lower() in EXTENSIONS or relative.as_posix() == f"{root.name}-summary.txt")):
            yield path


def make_archive(root, filename="ChestVision-experiment.zip"):
    root = root.resolve()
    archive = root / filename
    members = list(artifacts(root))
    with ZipFile(archive, "x", compression=ZIP_STORED, allowZip64=True) as output:
        for path in members:
            output.write(path, path.relative_to(root).as_posix())
    return archive
