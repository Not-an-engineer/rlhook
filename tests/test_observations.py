import numpy as np
import pytest
from games import line
from gymnasium import spaces

from rlhook import Audio, Grid, Image, ModelMismatchError, Numbers, ObservationError, RLHook, Video
from rlhook.observations import ObservationPipeline as Pipe


def test_scaled_numbers():
    p = Pipe([5, 50], Numbers([0, 0], [10, 100]))
    assert np.allclose(p.push([5, 50]), 0)
    assert np.allclose(p.push([0, 1000]), [-1, 1])


@pytest.mark.parametrize("shape,out", [((84, 84, 3), (3, 84, 84)), ((3, 60, 50), (3, 60, 50)), ((64, 48), (1, 64, 48)), ((40, 40, 1), (1, 40, 40))])
def test_images_detected(shape, out):
    p = Pipe(np.zeros(shape, np.uint8))
    assert p.kinds == {"": "image"} and p.space.shape == out and p.space.dtype == np.uint8


def test_image_channel_order_and_values():
    img = np.zeros((40, 50, 3), np.uint8)
    img[3, 7] = (10, 20, 30)
    assert list(Pipe(img).push(img)[:, 3, 7]) == [10, 20, 30]


def test_resize_and_gray():
    img = np.full((120, 160, 3), 200, np.uint8)
    out = Pipe(img, image_size=(40, 60), grayscale=True).push(img)
    assert out.shape == (1, 40, 60) and (out == 200).all()
    half = np.zeros((80, 80), np.uint8)
    half[:, 40:] = 255
    small = Pipe(half, image_size=40).push(half)[0]
    assert (small[:, :20] == 0).all() and (small[:, 20:] == 255).all()


def test_float_images():
    p = Pipe(np.zeros((40, 40, 3)), Image())
    assert (p.push(np.ones((40, 40, 3))) == 255).all()
    with pytest.raises(ObservationError, match="0..1"):
        p.push(np.full((40, 40, 3), 90.0))


def test_video_grid_audio():
    assert Pipe(np.zeros((4, 40, 40, 3), np.uint8)).space.shape == (12, 40, 40)
    assert Pipe(np.zeros((4, 40, 40), np.uint8), Video()).space.shape == (4, 40, 40)
    assert Pipe(np.zeros((12, 8, 8))).space.shape == (12, 8, 8)
    assert Pipe(np.zeros((8, 8, 12)), Grid(channels_last=True)).space.shape == (12, 8, 8)
    t = np.arange(4000) / 8000
    p = Pipe(t, Audio(bins=32))
    low, high = p.push(np.sin(2 * np.pi * 500 * t)), p.push(np.sin(2 * np.pi * 3000 * t))
    assert low[0].mean(1).argmax() < high[0].mean(1).argmax()
    ints = (np.sin(2 * np.pi * 500 * t) * 32767).astype(np.int16)
    assert np.allclose(Pipe(ints, Audio()).push(ints), low, atol=0.02)


def test_mixed_nested_and_tuple():
    value = {"cam": np.zeros((40, 40, 3), np.uint8), "car": {"speed": 3.0, "ok": True}}
    p = Pipe(value)
    assert set(p.space.spaces) == {"cam", "car.speed", "car.ok"}
    assert p.kinds["cam"] == "image"
    p = Pipe((np.zeros(3), np.zeros((40, 40), np.uint8)))
    assert p.kinds == {"0": "numbers", "1": "image"}
    with pytest.raises(ObservationError, match="keys changed"):
        Pipe({"a": 1, "b": 2}).push({"a": 1})


def test_frame_stack():
    p = Pipe([0, 0], frame_stack=3)
    assert p.push([1, 1]).tolist() == [[1, 1]] * 3
    assert p.push([2, 2]).tolist() == [[1, 1], [1, 1], [2, 2]]
    p.begin()
    assert p.push([5, 5]).tolist() == [[5, 5]] * 3
    img = np.zeros((40, 40, 3), np.uint8)
    assert Pipe(img, frame_stack=4).push(img).shape == (12, 40, 40)


@pytest.mark.parametrize("bad,match", [(None, "None"), ("hi", "numbers"), ([], "empty"), ({}, "empty"), ([np.nan], "NaN"), ({"a": object()}, "numbers")])
def test_bad_observations(bad, match):
    with pytest.raises(ObservationError, match=match):
        Pipe(bad).push(bad)


def test_shape_change():
    with pytest.raises(ObservationError, match="changed shape"):
        Pipe([1, 2]).push([1, 2, 3])


def test_observation_is_a_copy():
    state = np.zeros(3, np.float32)
    out = Pipe(state).push(state)
    state[0] = 9
    assert out[0] == 0
    img = np.zeros((40, 40), np.uint8)
    out = Pipe(img).push(img)
    img[0, 0] = 9
    assert out[0, 0, 0] == 0


def test_gym_spaces():
    space = spaces.Dict({"a": spaces.Discrete(3, start=1), "b": spaces.Tuple([spaces.MultiBinary(2), spaces.Box(0, 1, (2,))]), "c": spaces.MultiDiscrete([2, 3])})
    p = Pipe(None, space)
    out = p.push({"a": 2, "b": (np.array([1, 0]), np.array([0.5, 1])), "c": np.array([1, 2])})
    assert out["a"].tolist() == [0, 1, 0] and out["c"].tolist() == [0, 1, 0, 0, 1]
    assert p.space.contains(out)


@pytest.mark.parametrize("sample,kw", [
    (np.random.randint(0, 255, (60, 60, 3), np.uint8), {"image_size": 40, "grayscale": True, "frame_stack": 2}),
    (np.zeros((12, 8, 8)), {}),
    ({"cam": np.zeros((40, 40, 3), np.uint8), "speed": 1.0, "board": np.zeros((8, 8, 4))}, {}),
    ({"cam": np.zeros((40, 40, 3), np.uint8), "a.b": [1, 2]}, {"normalize": True, "frame_stack": 2}),
    (np.sin(np.arange(1000.0)), {"observation": Audio()}),
])  # fmt: skip
def test_training_and_reload(sample, kw):
    ai = line(obs=lambda: sample, algorithm_params={"n_steps": 16, "batch_size": 16, "n_epochs": 1}, **kw)
    ai.train(steps=32, progress_bar=False)
    before = ai.raw_output()["probabilities"]
    again = line(obs=lambda: sample, **kw)
    after = again.raw_output()["probabilities"]
    assert before == pytest.approx(after)
    assert again.act() in ("Left", "Right")


def test_changed_observation_is_explained():
    ai = line(algorithm_params={"n_steps": 8, "batch_size": 8})
    ai.train(steps=8, progress_bar=False)
    with pytest.raises(ModelMismatchError, match="different observations"):
        line(obs=lambda: [1, 2]).load()


def test_state_created_in_reset():
    s = {}
    ai = RLHook(lambda: [s["x"]], lambda: s.update(x=0), lambda: 1.0, lambda: True, verbose=0).action("a")
    ai.check()
