# Local branch handoff
GitHub connector returned 403 when attempting to create upgrade/vehicle-privacy-analytics.
Use local Git with your existing authentication. Do not copy the archive over uncommitted work. Clone fresh if possible, checkout a new branch, extract at repo root (will replace old README and requirements only). Preserve original tracked source history. Remove old generated imagery from the upgrade branch's current tree because consent/provenance is unknown; this does not remove historical commits.

```powershell
cd C:\Users\Admin\Desktop\IITB\placements\upgraded
git clone https://github.com/Ashok-kumar-banoth/Real-Time-Visual-Intelligence-System.git
cd Real-Time-Visual-Intelligence-System
git switch -c upgrade/vehicle-privacy-analytics
Expand-Archive -Path "$env:USERPROFILE\Downloads\vehicle_analytics_upgrade.zip" -DestinationPath . -Force
git rm -- output.mp4 output.png
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m trafficcv.benchmark --output results/windows_synthetic.json
.\.venv\Scripts\python.exe -m trafficcv.verify results/linux_synthetic.json results/windows_synthetic.json
.\.venv\Scripts\python.exe -m trafficcv.video --scenario low_light --output demo/traffic.avi --summary demo/summary.json
git status --short
```
Only after tests and reproduction pass, stage explicit files and push:
```powershell
git add README.md requirements.txt .gitignore .github trafficcv tests docs results/linux_synthetic.json results/windows_synthetic.json
git commit -m "Build CPU-first privacy-aware traffic analytics benchmark"
git push -u origin upgrade/vehicle-privacy-analytics
```
Do not merge until hosted Windows/Linux checks pass and real-model evaluation is complete. Send the PowerShell output and JSON reports to the assistant. No resume/log modifications until completion.
