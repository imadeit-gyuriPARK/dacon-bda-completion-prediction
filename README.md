# BDA 학습자 수료 예측

데이콘 BDA 학습자 수료 예측 대회 개인 참가 코드 (2025.07 ~ 08).
BDA 9기 학습자의 신청 설문(전공, 수강 목적, 희망 진로·직무, 자격증, 관심 회사, 주관식 응답 등)으로 수료 여부(중도 이탈 `withdrawal`)를 예측한다. 평가지표는 F1.

> 원래 Google Drive / Colab에서 작업하던 노트북을 2026.12에 git으로 옮긴 아카이브다.
> 커밋 이력은 실험 이력이 아니며, 실험 흐름은 아래 표와 폴더 순서로 정리했다.

## 핵심 아이디어

1. **설문 응답을 의지·적합도 신호로 구조화**: 전공, what to gain, 이전 참여 이력, 희망 진로(확정 여부·대학원/실무), 희망 직무, 자격증, 관심 도메인·회사, 온/오프라인 선호 등 14개 문항을 파생변수로 변환
2. **주관식 응답 의미 분석**: 수강 이유·추가 강의 희망 같은 서술형 응답을 문장 유사도로 범주화 (fuzzy matching은 시도 후 폐기)
3. **누적 feature importance 기준 변수 세트**: LGBM·CatBoost 중요도 누적 90 / 95 / 99%로 변수 세트를 나누고, one-hot 여부도 비교
4. **모델 13종 비교 → 상관관계 기반 stacking**: 모델별 OOF 예측을 저장하고, 예측 간 상관이 낮은 조합을 탐색해 LogisticRegression 메타모델로 stacking (Optuna로 메타모델·임계값 튜닝)

모델을 바꿔도 성능이 비슷한 구간에 수렴해서, 모델 선택보다 변수 재설계와 조합이 성능을 좌우한다는 것을 확인했다.

## 파이프라인

| 폴더 | 내용 |
|---|---|
| `notebooks/01_preprocess` | 자료형별 전처리 (train / test) |
| `notebooks/02_feature_engineering` | 설문 문항별 파생변수, 주관식 의미 분석, 파생변수 점검 |
| `notebooks/03_encoding_selection` | 인코딩, feature importance 기반 변수 세트(90/95/99%), no one-hot 세트 |
| `notebooks/04_models_95` | 변수 세트 95%로 모델 13종: LGBM, XGBoost, CatBoost(± one-hot), LightAutoML, TabNet, MLP, SVM, KNN, Logistic, Naive Bayes, rule-based |
| `notebooks/04_models_99` | 최종 조합에 들어간 99% 세트 모델 (LightAutoML, MLP, TabNet) |
| `notebooks/05_ensemble` | soft voting · blending · stacking 비교, 상관계수 기반 조합 탐색 + 최종 제출 |

## 결과

| 제출 | Public F1 |
|---|---|
| 최종: 8개 모델 stacking (LogisticRegression 메타모델) | **0.649** |

- 최종 조합: `cat_noonehot_95, lightautoml_noonehot_95, mlp_95, svm_95, knn_95, lightautoml_noonehot_99, mlp_99, tabnet_99`
- 노트북 안의 F1(0.7 ~ 0.8대)은 train OOF / 교차검증 값이라 리더보드 점수와 다르다.

## 실행 환경

Python, pandas, scikit-learn, LightGBM, XGBoost, CatBoost, LightAutoML, PyTorch TabNet, Optuna, RAPIDS(cuDF). Colab GPU(A100·L4·T4).

## 공개용으로 바꾼 것

- 데이터·중간 산출물·제출 파일 제외 (`data/README.md` 참고)
- 학습자 설문 데이터라 **출력은 그래프와 점수(F1·Best trial 등)만 남기고 나머지 텍스트·표 출력은 모두 삭제**
- Colab 계정 메타데이터 삭제, 절대경로 앞부분을 `data/`로 치환. 그 외 코드는 당시 그대로
- `Modeling_90`, CatBoost 중요도 기반 세트, 중간 조합 탐색 노트북 등 최종 흐름에서 빠진 실험은 제외
