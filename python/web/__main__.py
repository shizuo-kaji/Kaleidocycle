"""Open the offline Kaleidocycle Studio supplied with the Python package."""

import webbrowser
from pathlib import Path


if __name__ == "__main__":
    index = Path(__file__).resolve().with_name("index.html")
    print(index)
    webbrowser.open(index.as_uri(), new=2)
