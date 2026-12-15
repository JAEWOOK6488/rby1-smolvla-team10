# RB-Y1 SmolVLA 성공률 향상 연구 | 10조

## Quick Start

조교 평가에는 업로드된 최종 모델을 사용합니다. 재학습은 필요하지 않습니다. 12주차 실습 Python 환경을 활성화하고 아래 두 경로를 평가 PC에 맞게 지정합니다.

```bash
export RBY1_REPO="/실제/경로/lightwheel_rby1_transfer"
export RBY1_TA_SEEDS="/실제/경로/조교_평가_시드"

git lfs install
git clone https://github.com/JAEWOOK6488/rby1-smolvla-team10.git
cd rby1-smolvla-team10

git lfs pull &&
sha256sum -c weights_sha256.txt &&
bash eval_smolvla.sh --task all --policy-path ./pretrained_model \
  --output ./eval_ta --episodes 50 --seeds-dir "$RBY1_TA_SEEDS"
```

시드 폴더에는 `{"seeds": [...]}` 형식의 `T1.json`부터 `T10.json`까지 둡니다. 과업별 재계획 간격과 추론 보정은 자동으로 적용됩니다. [제출용 평가 명령어](evaluation-command.txt)

## 연구 개요

오라클 시범으로 학습한 SmolVLA에 파지 구간 손실 가중치(α12), 평균 기반 Noise16, 과업별 추론 보정을 적용했습니다. 동일 공개 시드 100000–100049에서 베이스라인 279/500회(55.8%), 최종 조합 434/500회(86.8%)였습니다. 최종 결과의 에피소드별 성공 여부(0 또는 100) 기준 표본 표준편차는 33.9%p입니다. [과업별 평가 결과](results/public_evaluation.json)에는 과업별 표본 표준편차가 포함되어 있습니다.

## 준비

- 12주차 실습 원본은 [cailab-hy/lightwheel_rby1_transfer](https://github.com/cailab-hy/lightwheel_rby1_transfer)입니다. 평가에 사용한 기준 커밋은 `6e869d5c95341c740e38fa8bebcc658bfaa6c64f`입니다.
- 공식 실습 절차에 따라 Isaac Sim 5.1, IsaacLab, LeRobot 및 RB-Y1 자산을 준비하고 실습용 Python 환경을 활성화합니다. Base 모델과 토크나이저를 새로 받아야 하는 설치 환경에서는 `HF_HUB_OFFLINE=0`을 지정합니다.
- `RBY1_REPO`는 위 실습 저장소의 경로입니다. 환경 활성화 스크립트가 있다면 `RBY1_ENV_FILE`에 지정할 수 있습니다.
- 최종 가중치는 이 저장소의 [pretrained_model](https://github.com/JAEWOOK6488/rby1-smolvla-team10/tree/main/pretrained_model)에 Git LFS로 제공합니다. `git lfs pull`로 받은 뒤 `sha256sum -c weights_sha256.txt`를 실행합니다. 이 모델로 바로 평가할 수 있습니다.

## 재현 순서

### 1. 오라클 시범 수집 및 LeRobot 변환

```bash
export RBY1_REPO="/실제/경로/lightwheel_rby1_transfer"
export RBY1_DATASETS_ROOT="$PWD/runs/datasets"
export RBY1_TRAIN_OUTPUT="$PWD/runs/training"
bash reproduce_training.sh data
```

수집 시드 0부터 과업별로 시도하고 성공 시범을 각 50개, 총 500개 저장합니다. 사용한 원래 시드 범위는 0–54였습니다. 수집 성공 여부에 따라 새로 생성한 에피소드 집합은 달라질 수 있습니다. 저장된 시범 수와 시드 범위를 검사한 후 과업별 데이터를 변환하고 한 데이터셋으로 병합합니다.

### 2. 베이스라인 학습 및 α12 추가 학습

```bash
bash reproduce_training.sh baseline
bash reproduce_training.sh alpha12
```

`lerobot/smolvla_base`에서 학습 시드 1000, 배치 16으로 25,000스텝을 실행하고 마지막 체크포인트를 사용합니다. 같은 데이터로 α12를 20,000스텝 추가 학습하고 마지막 체크포인트를 선택합니다. α12는 닫힘 전후 10스텝에 해당 팔 관절 오차의 비중을 높입니다. 제출 가중치는 이 최종 체크포인트의 `pretrained_model` 한 개입니다. [학습 코드](code/training)와 [학습 재현 스크립트](reproduce_training.sh)에 설정을 명시했습니다.

### 3. 최종 모델 평가

```bash
sha256sum -c weights_sha256.txt
bash eval_smolvla.sh --task all --policy-path ./pretrained_model --output ./eval_public --episodes 50
```

조교 평가에서는 [제출용 평가 명령](evaluation-command.txt)에 따라 `--seeds-dir`에 조교의 시드 목록 폴더를 지정합니다. 폴더에는 `T1.json`부터 `T10.json`까지 `{"seeds": [...]}` 형식의 파일이 필요합니다. 공개 검증에서는 공식 공개 목록이 기본값입니다. 과업 하나만 평가하려면 `--task T3`처럼 지정합니다. 재평가 시 출력 디렉터리를 새로 지정합니다.

[과업별 설정](evaluation_profiles.json)에 재계획 15스텝(T1·T2·T3·T8·T9·T10), 50스텝(T4·T5·T6·T7) 및 보정 인자를 지정했습니다. 동일 관측에서 16개 행동 계획을 생성해 평균하는 Noise16은 각 평가기에 적용했습니다. `--dry-run`으로 과업별 세부 명령을 확인할 수 있습니다. 평가는 공식 장면, 로봇과 카메라 3대, 15fps, `success_original`, [기준 최대 스텝](configs/eval_horizons.json)을 사용합니다.

기록한 전체 GPU 사용량의 최대치는 베이스라인 학습 구간 11,977 MiB(동시 미리보기 포함), α12 학습 7,289 MiB, 최종 조합 공개 평가 10,966 MiB였습니다. 측정 도구는 `nvidia-smi`입니다.

제출 실행기는 10개 과업의 명령 생성과 T3·T10 공개 시드 각 1회 시뮬레이터 실행을 확인했습니다. 한 에피소드의 재실행 결과는 기존 공개 평가와 달라질 수 있습니다. T3의 시드 100000은 기존 평가에서 성공했고 실행 확인에서는 실패했습니다. 위 86.8%는 저장한 500회 공개 평가 기록입니다.
