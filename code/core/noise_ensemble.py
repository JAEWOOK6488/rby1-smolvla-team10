"""SmolVLA flow matching noise 평균(ensemble) 추론 (W1-H3 단계 3 (A), report_20261201.md §9.4.3·§9.7).

추론할 때 시작 noise를 N개 뽑아 같은 관측으로 action chunk N개를 만들고, 평균한 chunk 1개를 실행한다.
  - 평가 환경(장면, 카메라, 15fps, 성공 판정, horizon)은 건드리지 않는다. 정책 추론 방식만 바꾼다.
  - 모델 가중치·학습과 무관하다. N = 1이면 원래 동작과 같다.
  - 관측(이미지·지시문·state)을 N번 복사해 batch로 한 번에 계산한다. VRAM은 반드시 직접 측정한다.
  - gripper 값도 평균한 뒤 기존 처리(0.5 문턱)를 따르므로, 사실상 N개 계획의 다수결이 된다.
  - 평균은 정규화된 action 공간에서 한다. 정규화가 선형이라 실제 관절 공간에서 평균한 것과 같다(오프라인 단계 2b와 동일).

사용:
    from noise_ensemble import enable_noise_ensemble
    policy = SmolVLAPolicy.from_pretrained(...); enable_noise_ensemble(policy, 16)
"""


def enable_noise_ensemble(policy, n: int):
    """policy.model.sample_actions를 감싸 noise N개 평균 chunk를 반환하게 한다. 외부에서 noise를 주면 그대로 원래 동작."""
    if n <= 1:
        return policy
    model = policy.model
    orig = model.sample_actions

    def sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        if noise is not None:
            return orig(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
        b = state.shape[0]

        def rep(x):
            return x.repeat_interleave(n, dim=0)

        noise = model.sample_noise((b * n, model.config.chunk_size, model.config.max_action_dim), state.device)
        out = orig([rep(x) for x in images], [rep(m) for m in img_masks], rep(lang_tokens), rep(lang_masks), rep(state),
                   noise=noise, **kwargs)
        return out.view(b, n, *out.shape[1:]).mean(dim=1)

    model.sample_actions = sample_actions
    policy.noise_samples = n
    return policy
