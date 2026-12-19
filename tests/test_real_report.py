"""Check published aggregate evidence integrity (not a new detector execution)."""
import json
from pathlib import Path

REPORT=Path(__file__).resolve().parents[1]/"results/windows_models_comparison.json"

def test_comparison_report_is_paired():
    report=json.loads(REPORT.read_text())
    assert report["images"]==50
    rows={(r["detector"],r["size"]):r for r in report["rows"]}
    assert set(rows)=={(d,s) for d in ("yolov3-opencv","yolov8-opencv","yolov8-ort") for s in (416,640)}
    for size in (416,640):
        a,b=rows["yolov8-opencv",size],rows["yolov8-ort",size]
        assert a["artifacts"]==b["artifacts"]
        assert a["metrics"]==b["metrics"]
        assert a["operating_points"]==b["operating_points"]
    for row in rows.values():
        for threshold,result in row["operating_points"].items():
            assert result["tp"]+result["fn"]==163
            assert abs(result["recall"]-result["tp"]/163)<1e-12
            assert abs(result["precision"]-result["tp"]/(result["tp"]+result["fp"]))<1e-12
