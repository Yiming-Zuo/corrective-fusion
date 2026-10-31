from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from corrective_fusion.cli import main

if __name__ == "__main__":
    main(["prepare-mechanism", *sys.argv[1:]])
