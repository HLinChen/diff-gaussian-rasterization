"""Run against the rebuilt extension on a CUDA host."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import diff_gaussian_rasterization as raster

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_geo_erosion_borders_and_sampling():
    d = torch.ones((9, 17), device="cuda")
    ref = d.bool()
    ref[0, 0] = False
    valid = d.bool()
    valid[4, 7] = False
    valid[-1, -1] = False
    alpha = d.clone()
    alpha[0, 3] = 0
    eye = torch.eye(3, device="cuda")
    t = torch.zeros(3, device="cuda")
    args = (d, ref, d, alpha, valid, eye, eye, t, eye, eye, t, eye, 0.2, 1., 0., 0.5)

    expected = ref & (alpha >= 0.5)
    expected[3:5, 6:8] = False
    expected[-2:, -2:] = False
    indices = expected.flatten().nonzero().flatten().int()
    idx, count, err, out, actual = raster.fused_mv_geo_filter(*args, 160, 7, True)
    n = indices.numel()
    assert count.item() == actual.item() == n
    assert torch.equal(idx[:n], indices) and torch.equal(out[:n], indices)
    assert not out[n:].any()
    assert torch.equal(err, expected.float() * 1e-6)
    poses = torch.cat((eye, t[None], t[None])).repeat(2, 1, 1)
    full = raster.fused_mv_geo_filter(*args, 13, 7, False, poses)
    assert torch.equal(full[0][:n], indices) and full[1].item() == n
    assert full[3].data_ptr() == full[0].data_ptr()
    for budget in [0, 1, 13, n - 1, n]:
        _, _, _, sub, taken = raster.fused_mv_geo_filter(*args, budget, 7, True)
        assert taken.item() == budget
        assert sub.unique().numel() == budget
        assert expected.flatten()[sub.long()].all()
        assert torch.equal(sub, raster.fused_mv_geo_filter(*args, budget, 7, True)[3])
    ref.zero_()
    _, count, err, out, actual = raster.fused_mv_geo_filter(*args, 9, 7, True)
    assert count.item() == actual.item() == 0
    assert not err.any() and not out.any()


def test_fractional_reprojection():
    # Half-pixel shift, different neighbor depth, and a strict threshold at equality.
    d = torch.ones((5, 9), device="cuda")
    eye = torch.eye(3, device="cuda")
    t = torch.tensor([0.5, 0., 0.], device="cuda")
    alpha = torch.arange(9, device="cuda").float().expand_as(d) / 8
    args = (d, d.bool(), 2*d, alpha, d.bool(), eye, eye, t, eye, eye, -t, eye, 0.2)
    x = torch.arange(9, device="cuda").expand_as(d)
    expected = (x >= 4) & (x < 8)
    for threshold, rel, passing in [(0.25, 0., False), (1., 1., False), (1., 0., True)]:
        idx, count, err, _, _ = raster.fused_mv_geo_filter(
            *args, threshold, rel, 0.5, 10, 0, False)
        mask = expected & passing
        assert torch.equal(idx[:count.item()], mask.flatten().nonzero().flatten().int())
        assert torch.equal(err, mask.float() * 0.25)


@pytest.mark.parametrize("n", [0, 1, 8, 11, 25])
def test_ncc_device_count(n):
    image = torch.arange(256, device="cuda").float().view(16, 16) / 256
    eye = torch.eye(3, device="cuda")
    t = torch.tensor([0.2, 0., 0.], device="cuda")
    offsets = torch.cartesian_prod(*([torch.arange(-1, 2, device="cuda")] * 2)).float()
    count = torch.tensor([n], dtype=torch.int32, device="cuda")

    def run(size, *tail):
        z = torch.ones(size, device="cuda")
        args = (image, image.square(), z[:, None].repeat(1, 2)*6.5, offsets,
                eye, eye, eye, t, F.pad(z[:, None], (2, 0)), z, z)
        res, valid = raster._C.fused_bilateral_ncc_forward(
            *args, z.bool(), 4, False, 0.1, -1., 0., False, 1e-6, *tail)
        # Deliberately enable the tail in backward to test its own count guard.
        grad = raster._C.fused_bilateral_ncc_backward(
            *args, z.byte(), z, 4, False, 0.1, False, 1e-6, *tail)
        return res, valid, *grad

    for padded, trimmed in zip(run(25, count), run(n)):
        assert torch.equal(padded[:n], trimmed)
        assert not padded[n:].any()


@pytest.mark.parametrize("invisible", [False, True])
def test_prepared_views_and_sign_scatter(invisible):
    eye = torch.eye(4, device="cuda")
    rs = SimpleNamespace(image_height=32, image_width=32, tanfovx=1., tanfovy=1.,
                         scale_modifier=1., viewmatrix=eye, projmatrix=eye,
                         campos=eye[3, :3], debug=False, prefiltered=False)
    means = torch.tensor([[0., 0., -1.], [0., 0., 1.], [0.1, 0., 1.]], device="cuda")
    opacity = torch.tensor([0.7, 0.8, 0.05], device="cuda")
    if invisible:
        opacity.zero_()
    scales = torch.full_like(means, 0.1)
    rotations = F.pad(torch.ones((3, 1), device="cuda"), (0, 3))
    args = (means, opacity, scales, rotations, None, rs)
    points = torch.tensor([[0., 0., 2.], [3., 0., 1.], [0., 0., -1.], [-0.8, 0., 1.]],
                          device="cuda").repeat(1031, 1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        full = raster.prepare_transmittance_view(*args)
        packed = raster.prepare_transmittance_view(*args, compact=True)
        assert packed[0] == full[0]
        assert packed[2].numel() == (0 if invisible else 80)
        assert packed[3].numel() == 4 * full[0]
        frozen = [buf.clone() for buf in packed[2:5]]
        T, inside = raster.evaluate_transmittance_single_view_with_inside(points, *args)
        assert inside.view(-1, 4).tolist() == [[True, False, False, True]] * 1031
        for view in (full, packed):
            for subset in (slice(None), slice(1, 3), slice(0, 0)):
                got, ok = raster.query_transmittance_view(points[subset], view)
                assert torch.equal(got, T[subset]) and torch.equal(ok, inside[subset])
            for iso in (0.5, 1., T[0].item()):
                labels = torch.where(inside, 1 + (T >= iso).int() + (T > iso).int(), 0).byte()
                state = torch.zeros_like(labels)
                raster.query_transmittance_sign_inplace(points, view, state, iso)
                assert torch.equal(state, labels)
                for dtype in (torch.int32, torch.int64):
                    active = torch.arange(len(points), device="cuda", dtype=dtype).flip(0) * 2
                    state = (torch.arange(2*len(points), device="cuda") % 4).byte()
                    expected = state.clone()
                    expected[active.long()] = torch.maximum(state[active.long()], labels)
                    raster.query_transmittance_sign_inplace(points, view, state, iso, active)
                    assert torch.equal(state, expected)
        assert all(torch.equal(a, b) for a, b in zip(frozen, packed[2:5]))

        # Capture only steady-state calls. Preparation sizes variable-length
        # Gaussian storage on the host and is deliberately outside capture.
        d = torch.ones((5, 9), device="cuda")
        ref = d.bool()
        K = torch.eye(3, device="cuda")
        t = torch.zeros(3, device="cuda")
        state = torch.zeros_like(inside, dtype=torch.uint8)

        def step():
            geo = raster.fused_mv_geo_filter(
                d, ref, d, d, d.bool(), K, K, t, K, K, t, K, 0.2, 1., 0., 0.5, 11, 9, True)
            state.zero_()
            raster.query_transmittance_sign_inplace(points, packed, state)
            return geo[-1], raster.query_transmittance_view(points, packed)

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual, (values, mask) = step()
        graph.replay()
        assert actual.item() == 11 and torch.equal(values, T) and torch.equal(mask, inside)
        assert torch.equal(state > 0, inside)
        ref.zero_()
        points[:, 2] = -1.
        graph.replay()
        assert actual.item() == 0 and not mask.any() and not state.any() and not values.any()
