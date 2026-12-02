from pathlib import Path
import requests
RECORD_ID="21390581"
DATA=Path("data"); DATA.mkdir(exist_ok=True)
def main():
    response=requests.get(f"https://zenodo.org/api/records/{RECORD_ID}",timeout=60)
    response.raise_for_status()
    record=response.json()
    files={x["key"]:x for x in record.get("files",[])}
    expected={"candidates.csv","jobs.csv","history.csv"}
    missing=expected-set(files)
    if missing:
        print("Expected files not found:",sorted(missing))
        print("Files on record:",sorted(files))
        raise SystemExit("Check the Zenodo record file names before proceeding.")
    for name in sorted(expected):
        target=DATA/name
        print("Downloading",name)
        with requests.get(files[name]["links"]["self"],stream=True,timeout=180) as r:
            r.raise_for_status()
            with target.open("wb") as f:
                for chunk in r.iter_content(1024*1024):
                    if chunk:f.write(chunk)
        print("Saved",target,target.stat().st_size,"bytes")
if __name__=="__main__":main()
