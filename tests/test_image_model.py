import re

import numpy as np
import pytest
from conftest import PHASE2_NOTEBOOK, clip_is_downloaded, notebook_code, notebook_function
from PIL import Image

from fakenews import config
from fakenews.image_model import prepare_image, to_pixels


def two_colour_image(width, height, mode="RGB"):
    """Left half red, right half blue."""
    img = Image.new("RGB", (width, height), (255, 0, 0))
    img.paste((0, 0, 255), (width // 2, 0, width, height))
    return img.convert(mode)


@pytest.mark.parametrize("size", [(400, 200), (200, 400), (224, 224), (50, 30), (1000, 999)])
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_prepare_image_gives_224_rgb(size, mode):
    out = prepare_image(two_colour_image(*size, mode=mode))
    assert out.size == (224, 224) and out.mode == "RGB"


def test_prepare_image_keeps_the_centre():
    out = np.asarray(prepare_image(two_colour_image(800, 200)))   # wide picture: the sides are cut off
    assert out[112, 10].tolist() == [255, 0, 0]       # left edge of the crop is still the red half
    assert out[112, 213].tolist() == [0, 0, 255]      # right edge is the blue half


def test_to_pixels_normalises_like_clip():
    x = to_pixels(Image.new("RGB", (224, 224), (255, 255, 255)))
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    expected = (1 - np.array(config.CLIP_MEAN)) / np.array(config.CLIP_STD)
    assert np.allclose(x[:, 0, 0], expected, atol=1e-6)


def notebook_settings():
    """The settings and image helpers defined in the Phase 2 notebook, run for real."""
    cells = notebook_code(PHASE2_NOTEBOOK)
    settings = next(s for s in cells if re.search(r"^CLIP_NAME\s*=", s, flags=re.M))
    constants = "\n".join(re.findall(r"^CLIP_(?:MEAN|STD)\s*=.*$", "\n".join(cells), flags=re.M))
    ns = {"np": np, "Image": Image}
    exec("\n\n".join([settings, constants, notebook_function(PHASE2_NOTEBOOK, "prepare_image"),
                      notebook_function(PHASE2_NOTEBOOK, "to_pixels")]), ns)
    return ns


def test_settings_match_notebook():
    ns = notebook_settings()
    assert ns["CLIP_NAME"] == config.CLIP_MODEL_ID
    assert ns["IMAGE_SIZE"] == config.CLIP_IMAGE_SIZE
    assert ns["MAX_LEN"] == config.MAX_LEN
    assert ns["CLIP_MEAN"] == config.CLIP_MEAN and ns["CLIP_STD"] == config.CLIP_STD
    assert f"max_length={config.CLIP_MAX_TOKENS}," in notebook_function(PHASE2_NOTEBOOK, "embed_texts")


def test_image_steps_match_notebook():
    """The app must prepare images exactly like the notebook did when the fusion was fitted."""
    ns = notebook_settings()
    rng = np.random.default_rng(0)
    for size in [(640, 480), (300, 500), (224, 224), (90, 61)]:
        img = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
        ours, theirs = prepare_image(img), ns["prepare_image"](img)
        assert np.array_equal(np.asarray(ours), np.asarray(theirs))
        assert np.array_equal(to_pixels(ours), ns["to_pixels"](theirs))


@pytest.mark.skipif(not clip_is_downloaded(), reason="CLIP is not downloaded yet")
def test_image_steps_match_the_official_clip_preprocessor():
    """Our few lines of PIL must give the same pixels as CLIP's own preprocessor (its PIL version)."""
    try:
        from transformers import CLIPImageProcessorPil as Official     # transformers 5
    except ImportError:
        from transformers import CLIPImageProcessor as Official        # transformers 4
    official = Official.from_pretrained(config.CLIP_MODEL_ID)
    rng = np.random.default_rng(3)
    for width, height in [(640, 427), (427, 640), (1024, 768), (300, 500), (90, 61), (225, 224), (2000, 500)]:
        small = Image.fromarray(rng.integers(0, 256, (height // 8 + 1, width // 8 + 1, 3), dtype=np.uint8))
        img = small.resize((width, height), Image.BILINEAR)
        expected = official(images=[img], return_tensors="np")["pixel_values"][0]
        assert np.allclose(to_pixels(prepare_image(img)), expected, atol=1e-5), (width, height)


@pytest.mark.skipif(not clip_is_downloaded(), reason="CLIP is not downloaded yet")
def test_clip_matches_a_picture_to_its_description():
    from fakenews.image_model import ImageTextModel, image_text_similarity

    clip = ImageTextModel()
    red = Image.new("RGB", (300, 200), (220, 20, 20))
    image_emb = clip.embed_images([red])
    text_emb = clip.embed_texts(["a plain red picture", "a photo of a green forest"])
    assert image_emb.shape == (1, 512) and text_emb.shape == (2, 512)
    assert np.allclose(np.linalg.norm(np.vstack([image_emb, text_emb]), axis=1), 1, atol=1e-5)

    match, mismatch = (image_emb @ text_emb.T)[0]
    assert match > mismatch
    assert clip.similarity(red, "a plain red picture") == pytest.approx(match, abs=1e-5)
    assert image_text_similarity(red, "a plain red picture", clip) == pytest.approx(match, abs=1e-5)
