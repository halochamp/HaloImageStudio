#!/bin/bash
# Double-click in Finder: installs HaloImageStudio (Python packages, and on request the model weights).
cd "$(dirname "$0")" || exit 1
./install.sh
echo
read -r -p "Press Return to close this window." _
