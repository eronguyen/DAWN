"""Models.

    motion_director/   the diffusion model that generates the motion
        sd15.py        SD15Director: Stable Diffusion 1.5, instruct-pix2pix layout
    action_expert/     the module that turns the context into an action chunk
        edp.py         EnhancedDiffusionPolicy: encoder-decoder transformer, EDM
        smile.py       SmileCodec, SmileActionExpert(EDP): B-spline coefficient action space
    arch/              how the two meet
        dawn.py        Dawn: director -> motion -> action expert; `sample` (inference),
                       the two training losses, validation sampling, exports
    pixel_motion/      the motion: optical flow t -> t + k as an HSV image
        estimator.py   PixelMotionEstimator (RAFT) and the training target
        utils.py       flow <-> HSV image, flow metrics, arrows
    encoder/           the frozen encoders of the inputs
        dino.py        DinoEncoder: DINOv3 tokens of the observation
        clip.py        ClipEncoder: CLIP states of the instruction, and their cache
    common/            image fitting
"""
