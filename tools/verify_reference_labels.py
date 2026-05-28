from __future__ import annotations

import json
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import app


def multipart_payload(fields: dict[str, str], file_path: Path) -> tuple[bytes, str]:
    boundary = "----CodexReferenceLabelVerification"
    items: list[bytes] = []
    for name, value in fields.items():
        items.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    items.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="reference_files"; filename="{file_path.name}"\r\n'
            "Content-Type: text/csv\r\n\r\n"
        ).encode("utf-8")
        + file_path.read_bytes()
        + b"\r\n"
    )
    items.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(items), boundary


def main() -> None:
    temp = Path(tempfile.mkdtemp(prefix="reference_endpoint_verification_"))
    app.REFERENCE_LABEL_DIR = temp / "labels"
    source = temp / "LFP_RPT_discharge.csv"
    rows = 101
    pd.DataFrame(
        {
            "time_s": np.arange(rows) * 36.0,
            "current_a": np.full(rows, -1.0),
            "voltage_v": np.linspace(3.5, 2.8, rows),
            "temperature_c": np.full(rows, 25.0),
            "charge_ah": np.linspace(0, 1.0, rows),
        }
    ).to_csv(source, index=False)
    server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    body, boundary = multipart_payload(
        {"bol_capacity_ah": "1.100", "cycle_index": "RPT_300", "complete_reference_confirmed": "yes"},
        source,
    )
    request = urllib.request.Request(
        base + "/api/reference-labels",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    response = json.loads(urllib.request.urlopen(request).read().decode("utf-8"))
    download_url = response["results"][0]["download_url"]
    downloaded = urllib.request.urlopen(base + download_url).read()
    page = urllib.request.urlopen(base + "/").read().decode("utf-8")
    output = pd.read_csv(temp / "labels" / response["results"][0]["output_name"])
    server.shutdown()
    print(
        json.dumps(
            {
                "formal_ready": response["formal_ready"],
                "page_has_generator": "参考标签生成器" in page,
                "download_bytes": len(downloaded),
                "has_soc_raw_pct": "soc_raw_pct" in output,
                "has_soh_raw_pct": "soh_raw_pct" in output,
                "soh_raw_pct": round(float(output["soh_raw_pct"].iloc[0]), 2),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
