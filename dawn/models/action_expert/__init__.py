"""The action expert: turns the context (text, observation, motion, proprio) into an action chunk.

    edp.py     EnhancedDiffusionPolicy (EDP): encoder-decoder transformer, EDM objective
    smile.py   SmileActionExpert(EDP): the same network denoising B-spline coefficients of the
               chunk (SmileCodec) instead of its steps

The class is named by `_target_` in the config (configs/model/expert) and built by
Hydra (`build_expert` in dawn/models/arch/dawn.py).
"""
