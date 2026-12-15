"""grasp 구간 가중 loss로 lerobot-train 실행 (C-1, report/work1/report_20261201.md §10.4).

  python vla_lab/scripts/train_grasp_weighted.py --grasp-alpha 4 --grasp-window 10 --max-vram-gb 7.0 -- <lerobot-train 인자>

최종 제출 모델(α12)은 --grasp-alpha 12 --grasp-window 10, baseline 25k에서 2만 step 추가 학습으로 만들었다
(실행 예: vla_lab/grasp_research/README.md "학습 개선" 절).

train_smolvla.py와 같은 VRAM 상한·최대 메모리 보고를 하고, SmolVLA의 flow matching loss에 가중치를 준다.
- VLAFlowMatching.forward가 돌려주는 원소별 loss (batch × chunk × max_action_dim, 정규화된 action 공간)에 W를 곱한다.
- 정답 action chunk에서 그리퍼 열기→닫기 전환 step c (그리퍼 14 = 오른손, 15 = 왼손; 정규화 값의 chunk 내 중간값 기준,
  열림·닫힘 차이 > 1.0 정규화 단위인 chunk만)를 찾아, 그 손의 팔 관절 7개 × [c − window, c + window] 원소에 W = 1 + alpha.
- 전체 크기를 유지하도록 loss × W × (원소 수 / ΣW). alpha = 0이면 기존 loss와 똑같다(대조군).
추론 코드와 저장되는 모델 형식은 바뀌지 않는다.
"""
import argparse
import atexit
import sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--max-vram-gb", type=float, default=7.5)
p.add_argument("--grasp-alpha", type=float, default=4.0, help="grasp 구간 원소의 추가 가중치 (W = 1 + alpha). 0 = 기존 loss")
p.add_argument("--grasp-window", type=int, default=10, help="닫기 전환 step 앞뒤로 가중할 step 수")
a, rest = p.parse_known_args()
rest = rest[1:] if rest and rest[0] == "--" else rest

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

total = torch.cuda.get_device_properties(0).total_memory
fraction = min(1.0, a.max_vram_gb * 1024 ** 3 / total)
torch.cuda.set_per_process_memory_fraction(fraction, 0)
print(f"VRAM cap: {a.max_vram_gb} GB of {total / 1024 ** 3:.1f} GB (fraction {fraction:.3f})", flush=True)
print(f"GRASP WEIGHT: alpha {a.grasp_alpha}, window ±{a.grasp_window} steps", flush=True)

GRIP = ((14, slice(0, 7)), (15, slice(7, 14)))  # (그리퍼 차원, 그 손의 팔 관절)
_stats = {"calls": 0, "weighted": 0.0, "elems16": 0.0, "with_close": 0.0, "samples": 0.0}


def grasp_weights(actions, alpha, window):
    """actions: (B, T, D) 정규화된 정답 action → W (B, T, D)."""
    W = torch.ones_like(actions)
    if alpha == 0:
        return W, 0, 0
    B, T, _ = actions.shape
    hit_any = torch.zeros(B, dtype=torch.bool, device=actions.device)
    for gcol, arm in GRIP:
        g = actions[:, :, gcol]
        hi, lo = g.max(1).values, g.min(1).values
        valid = (hi - lo) > 1.0
        opened = g > ((hi + lo) / 2)[:, None]
        trans = (opened[:, :-1] & ~opened[:, 1:]) & valid[:, None]  # step t → t+1 에서 닫힘: 닫힌 첫 step = t+1
        ind = torch.zeros(B, T, device=actions.device)
        ind[:, 1:] = trans.float()
        near = F.max_pool1d(ind[:, None, :], kernel_size=2 * window + 1, stride=1, padding=window)[:, 0] > 0
        W[:, :, arm] += alpha * near[:, :, None].float()
        hit_any |= trans.any(1)
    weighted = float((W[:, :, :16] > 1).sum())
    return W, weighted, int(hit_any.sum())


from lerobot.policies.smolvla import modeling_smolvla as M  # noqa: E402

_orig_forward = M.VLAFlowMatching.forward


def weighted_forward(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None):
    losses = _orig_forward(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
    W, nw, nhit = grasp_weights(actions.detach(), a.grasp_alpha, a.grasp_window)
    _stats["calls"] += 1
    _stats["weighted"] += nw
    _stats["elems16"] += actions.shape[0] * actions.shape[1] * 16
    _stats["with_close"] += nhit
    _stats["samples"] += actions.shape[0]
    if _stats["calls"] in (1, 100) or _stats["calls"] % 5000 == 0:
        print(f"GRASP WEIGHT stats after {_stats['calls']} batches: weighted elements {_stats['weighted'] / _stats['elems16']:.2%} "
              f"of 50×16, samples with a close {_stats['with_close'] / max(_stats['samples'], 1):.1%}", flush=True)
    if a.grasp_alpha == 0:
        return losses
    return losses * W * (W.numel() / W.sum())


M.VLAFlowMatching.forward = weighted_forward


@atexit.register
def report():
    print(f"PEAK torch reserved {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GB, "
          f"allocated {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB", flush=True)
    if _stats["samples"]:
        print(f"GRASP WEIGHT final: weighted elements {_stats['weighted'] / _stats['elems16']:.2%}, "
              f"samples with a close {_stats['with_close'] / _stats['samples']:.1%}", flush=True)


sys.argv = ["lerobot-train", *rest]
from lerobot.scripts.lerobot_train import main  # noqa: E402

main()
