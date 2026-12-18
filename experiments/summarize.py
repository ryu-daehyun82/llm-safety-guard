"""Recompute recorded correctness counts from the four result files, offline."""

from collections import Counter
import json
from pathlib import Path


def _stats(runs):
    if not runs or any(type(run.get("correct")) is not bool for run in runs):
        raise ValueError("Scored runs must have boolean correct flags")
    correct = sum(run["correct"] for run in runs)
    return correct, len(runs), 100 * correct / len(runs)


def _runs(document, temp=None, group="fact_questions"):
    return [run for question in document[group]
            for run in (question["runs"][temp] if temp is not None else question["runs"])]


def render_summary(root=None):
    root = Path(root) if root is not None else Path(__file__).parent / "results"
    lines = []
    for label in ("qwen2.5-32b", "qwen2.5-14b"):
        baseline, variable = [json.loads((root / label / (mode + ".json")).read_text(encoding="utf-8"))
                              for mode in ("baseline", "variable")]
        if baseline["meta"]["model"] != variable["meta"]["model"]:
            raise ValueError("Model mismatch")
        for group in ("fact_questions", "uncertain_questions"):
            if [(q["question"], q.get("answer"), q["category"]) for q in baseline[group]] != [
                (q["question"], q.get("answer"), q["category"]) for q in variable[group]]:
                raise ValueError("Question sets differ")
        temps = sorted(baseline["fact_questions"][0]["runs"], key=float)
        for doc in (baseline, variable):
            for group in ("fact_questions", "uncertain_questions"):
                for q in doc[group]:
                    groups = q["runs"].values() if isinstance(q["runs"], dict) else [q["runs"]]
                    if any(len(runs) != doc["meta"]["n_runs"] for runs in groups):
                        raise ValueError("Repetition count mismatch")
        fixed = {temp: _stats(_runs(baseline, temp)) for temp in temps}
        var = _stats(_runs(variable))
        # Check stored summaries but never use them as the calculation input.
        for temp, (correct, total, accuracy) in fixed.items():
            if baseline["summary"][temp] != {"correct": correct, "total": total, "accuracy": accuracy}:
                raise ValueError("Stored baseline summary differs from raw runs")
        if any(variable["summary"][k] != v for k, v in zip(("correct", "total", "accuracy"), var)):
            raise ValueError("Stored variable summary differs from raw runs")
        best = max(temps, key=lambda temp: fixed[temp][2])
        lines.extend([
            f"Model: {baseline['meta']['model']}",
            f"Recorded timestamps: baseline={baseline['meta']['timestamp']}; variable={variable['meta']['timestamp']}",
            f"Questions: scored={len(baseline['fact_questions'])}; unscored uncertain={len(baseline['uncertain_questions'])}; repeats={baseline['meta']['n_runs']}",
            f"Runs: baseline scored={sum(v[1] for v in fixed.values())}, all={sum(len(_runs(baseline,t,g)) for t in temps for g in ('fact_questions','uncertain_questions'))}; variable scored={var[1]}, all={sum(len(_runs(variable,group=g)) for g in ('fact_questions','uncertain_questions'))}",
            "| Fixed temperature | Fixed correct/total | Fixed accuracy | Variable accuracy | Variable - fixed (pp) |",
            "|---|---|---|---|---|",
        ])
        for temp in temps:
            correct, total, accuracy = fixed[temp]
            lines.append(f"| {temp} | {correct}/{total} | {accuracy:.1f}% | {var[2]:.1f}% | {var[2]-accuracy:+.1f} |")
        lines.extend([
            f"Variable correct/total: {var[0]}/{var[1]}",
            f"Categories compared with best fixed temperature={best}:",
            "| Category | Fixed correct/total | Fixed accuracy | Variable correct/total | Variable accuracy | Delta (pp) |",
            "|---|---|---|---|---|---|",
        ])
        for category in sorted(Counter(q["category"] for q in baseline["fact_questions"])):
            b = _stats([r for q in baseline["fact_questions"] if q["category"] == category for r in q["runs"][best]])
            v = _stats([r for q in variable["fact_questions"] if q["category"] == category for r in q["runs"]])
            lines.append(f"| {category} | {b[0]}/{b[1]} | {b[2]:.1f}% | {v[0]}/{v[1]} | {v[2]:.1f}% | {v[2]-b[2]:+.1f} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    print(render_summary(), end="")
