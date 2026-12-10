import json

from clinical_posttrain.cli import main
from clinical_posttrain.evals.timeline import alerts, load_timeline


def _result(root, step, eval_name, score, mdd):
    d = root / str(step) / eval_name
    d.mkdir(parents=True)
    data = {
        "systems": {
            "model": {
                "score": {
                    "estimate": score,
                    "low": score - 0.05,
                    "high": score + 0.05,
                    "level": 0.95,
                },
                "mdd_vs_independent_system": mdd,
            }
        }
    }
    (d / "results.json").write_text(json.dumps(data))


def test_alert_only_beyond_detectable_difference(tmp_path):
    for step, score in [(100, 0.60), (200, 0.62), (300, 0.58), (400, 0.45)]:
        _result(tmp_path, step, "medqa", score, mdd=0.08)
    tl = load_timeline(tmp_path)
    assert [p.step for p in tl["medqa"]["model"]] == [100, 200, 300, 400]
    found = alerts(tl)
    assert len(found) == 1
    assert (found[0].from_step, found[0].to_step) == (300, 400)
    assert found[0].drop == 0.13


def test_cli_alerts_exit_code(tmp_path, capsys):
    _result(tmp_path, 1, "e", 0.9, 0.05)
    _result(tmp_path, 2, "e", 0.5, 0.05)
    assert main(["alerts", str(tmp_path), "--fail"]) == 1
    assert "dropped" in capsys.readouterr().out
