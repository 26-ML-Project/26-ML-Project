"""Website Fingerprinting 프로젝트: 모델 결과를 같은 형식으로 저장하는 공용 함수.

모든 모델 노트북이 save_result()로 예측값을 저장하면, 시각화 노트북이
같은 형식의 파일에서 모든 지표와 그래프를 한 곳에서 계산한다.

저장 위치: RESULT_DIR / "<scenario>__<model>.pkl"   (예: closed__LogisticRegression.pkl)
저장 내용: schema_version, model, scenario, best_params, classes,
           test {y_true, y_pred, y_score}, val {같은 구조} 또는 None,
           tuning (dict 목록) 또는 None, fit_seconds, saved_at

라벨 규칙: closed 0~94 / open_binary 1(모니터링), -1(비모니터링) / open_multi 0~94, -1
y_score:  closed, open_multi -> (샘플 수, 클래스 수) 확률 (열 순서는 classes와 같음)
          open_binary        -> (샘플 수,) 양성(1)일 점수 하나
"""
import pickle
import time
from pathlib import Path

import numpy as np

RESULT_DIR = Path("/content/drive/MyDrive/26_ML_Project/results")
SCENARIOS = {"closed", "open_binary", "open_multi"}
SCHEMA_VERSION = 1


def _allowed_labels(scenario):
    if scenario == "closed":
        return set(range(95))
    if scenario == "open_binary":
        return {-1, 1}
    return set(range(95)) | {-1}


def _pack(name, scenario, classes, y_true, y_pred, y_score):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError(f"{name}: y_true와 y_pred의 길이가 다릅니다 ({len(y_true)} vs {len(y_pred)})")
    bad = (set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist())) - _allowed_labels(scenario)
    if bad:
        raise ValueError(f"{name}: {scenario}에서 쓸 수 없는 라벨이 있습니다: {sorted(bad)[:5]}")
    if y_score is not None:
        y_score = np.asarray(y_score)
        if len(y_score) != len(y_true):
            raise ValueError(f"{name}: y_score의 길이가 y_true와 다릅니다")
        if y_score.ndim == 2 and y_score.shape[1] != len(classes):
            raise ValueError(f"{name}: y_score의 열 수({y_score.shape[1]})와 classes 수({len(classes)})가 다릅니다")
    return {"y_true": y_true, "y_pred": y_pred, "y_score": y_score}


def _acc(d):
    """정답과 예측이 같은 비율(정확도). d가 None이면 None."""
    return None if d is None else float((d["y_true"] == d["y_pred"]).mean())


def save_result(model, scenario, best_params, classes,
                y_true_test, y_pred_test, y_score_test=None,
                y_true_val=None, y_pred_val=None, y_score_val=None,
                tuning=None, fit_seconds=None, result_dir=RESULT_DIR):
    """모델 하나, 시나리오 하나의 결과를 pkl 한 개로 저장한다."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario는 {sorted(SCENARIOS)} 중 하나여야 합니다: {scenario}")
    classes = [int(c) for c in classes]
    out = {
        "schema_version": SCHEMA_VERSION,
        "model": str(model),
        "scenario": scenario,
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in dict(best_params).items()},
        "classes": classes,
        "test": _pack("test", scenario, classes, y_true_test, y_pred_test, y_score_test),
        "val": None if y_true_val is None else _pack("val", scenario, classes, y_true_val, y_pred_val, y_score_val),
        "tuning": tuning.to_dict("records") if hasattr(tuning, "to_dict") else tuning,
        "fit_seconds": fit_seconds,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / f"{scenario}__{model}.pkl"
    with open(path, "wb") as f:
        pickle.dump(out, f)
    v, t = _acc(out["val"]), _acc(out["test"])
    print(f"[{scenario}] {model}  val acc: {'-' if v is None else format(v, '.4f')}  test acc: {t:.4f}")
    print("saved:", path)
    return path


def load_results(scenario=None, result_dir=RESULT_DIR):
    """저장된 결과를 모두 읽어 목록으로 돌려준다 (scenario를 주면 그 시나리오만)."""
    results = []
    for p in sorted(Path(result_dir).glob("*__*.pkl")):
        with open(p, "rb") as f:
            r = pickle.load(f)
        if scenario is None or r["scenario"] == scenario:
            results.append(r)
    return results
