"""Download the exact public challenge files linked by the original notebook."""

import ast
from pathlib import Path
from urllib.request import urlopen

FILES = {
    "sessions.py": "1JEVRT8U7eD1XKSzs0PcI1aP3QI9sMJKz",
    "ins_bars.parquet": "1UP6Yr4XYHl9iaqX9BlbuGaVpcp1Os2xo",
    "ins_headlines.parquet": "1E_1TrSYdXOEiNxjTRxCOT0XQX65gxmn7",
    "ins_returns.parquet": "1yep_-avWzvVxCRIo4CNkjiZyCv7i2p09",
    "oos_bars.parquet": "1MPaC1U8V2GUZrpAAwB2RpuLdRu2uVcBi",
    "oos_headlines.parquet": "1cmNZbk5ILzz_grgFYcxEpj1HToaoIQ2M",
}


def download(directory=Path(__file__).resolve().parent / "data"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, file_id in FILES.items():
        path = directory / name
        if path.exists():
            payload = path.read_bytes()
        else:
            print(f"Downloading {name}...", flush=True)
            with urlopen(f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t", timeout=90) as response:
                payload = response.read()
        if name.endswith(".parquet"):
            if not (payload.startswith(b"PAR1") and payload.endswith(b"PAR1")):
                raise RuntimeError(f"{name}: download is not a Parquet file (check Drive sharing/access).")
        else:
            ast.parse(payload.decode(), filename=name)
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".download")
            temporary.write_bytes(payload)
            temporary.replace(path)
    print(f"Challenge files ready in {directory.resolve()}")


if __name__ == "__main__":
    download()
