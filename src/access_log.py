"""Record every access to an external source."""

import csv
from datetime import UTC, date, datetime
from pathlib import Path

FIELDS = ["url", "access_date", "excerpt_used", "status"]


def read_accesses(path: Path) -> list[dict[str, str]]:
    """Read the access log.

    Parameters
    ----------
    path : Path
        Location of ``access_log.csv``. A missing file is an empty log.

    Returns
    -------
    list of dict
        One dictionary per access.
    """
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def download_date(path: Path) -> date:
    """Return the date on which a raw file was saved.

    Raw files are never modified, so a rerun with saved files reports the date
    of the real access instead of the date of the rerun.

    Parameters
    ----------
    path : Path
        Existing raw file.

    Returns
    -------
    date
        UTC date of the last modification.
    """
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).date()


def record_accesses(
    path: Path,
    entries: list[tuple[str, str, date]],
    status: str = "verified",
) -> int:
    """Append accesses, skipping a URL already logged on the same date.

    Parameters
    ----------
    path : Path
        Location of ``access_log.csv``.
    entries : list of tuple
        URL, description of the content used and date of the access.
    status : str
        ``verified`` or ``unverified: <reason>``.

    Returns
    -------
    int
        Number of rows added.
    """
    rows = read_accesses(path)
    seen = {(row["url"], row["access_date"]) for row in rows}
    added = 0
    for url, excerpt, access_date in entries:
        day = access_date.isoformat()
        if (url, day) in seen:
            continue
        seen.add((url, day))
        rows.append(dict(zip(FIELDS, (url, day, excerpt, status), strict=True)))
        added += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return added
