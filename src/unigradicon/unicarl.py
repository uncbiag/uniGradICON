"""uniCARL-XL: the uniCARL architecture with every channel width doubled, plus a second
full-resolution step (50k training steps).

The network definition and faster 3D blurs (LNCC and fpc.Blur) are vendored here so this CLI
runs on the released icon_registration (>=1.1.9) without changes to it.
"""
import functools
import os

import numpy as np
import torch
import torch.nn.functional as F

import icon_registration as icon
import icon_registration.carl as carl
import icon_registration.itk_wrapper
import icon_registration.networks as networks
import icon_registration.unicarl.affine_decomposition as affine_decomposition
import icon_registration.unicarl.fixed_point_carl as fpc
import icon_registration.unicarl.register as register
from icon_registration import config
from icon_registration.losses import _get_gaussian_kernel1d
from icon_registration.unicarl.dataset import reorient

from unigradicon import maybe_cast

input_shape = [1, 1, 160, 160, 160]

WEIGHTS_NAME = "secondstep_50k"
WEIGHTS_URL = "https://huggingface.co/fdehfdsadfsa/unicarl-xl-secondstep/resolve/main/"
WEIGHTS_SHA256 = "ca331db44875620ec1ef08935c2deca4c6aa6b36b9972674b45003445592f4cc"
WEIGHTS_DIR = "network_weights/unicarl_xl/"

# Foreground-crop margin of the preprocessing: the XL checkpoints were trained with the
# training loader's additional_crop_pixels=4.
CROP = 4


# ---------------------------------------------------------------------------------------------
# Fast 3D Gaussian blurs for LNCC and fpc.Blur (vendored from icon_registration's
# development branch).
#
# A "same"-padded separable Gaussian blur is a fixed linear map along each axis, so it can be
# applied as three small matrix products instead of three single-channel conv3d calls: 2-10x
# faster on GPU, equal to the conv version to ~1e-16 in float64. Wrapping it in an
# autograd.Function whose backward applies the transposed matrices saves only the matrices for
# the backward instead of a copy of the input per axis, which matters for instance optimization
# at 160^3.
# ---------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _pad_blur_matrix(n, kernel_size, sigma, mode, device, dtype):
    """[n, n] matrix of the 1D map: pad by kernel_size // 2 on each side with `mode`, then
    convolve with the Gaussian kernel. kernel_size must be odd."""
    kernel1d = _get_gaussian_kernel1d(kernel_size=kernel_size, sigma=sigma).double()
    eye = torch.eye(n, dtype=torch.float64)[:, None, :]
    out = torch.conv1d(F.pad(eye, (kernel_size // 2,) * 2, mode), kernel1d[None, None, :])
    return out[:, 0, :].T.to(device, dtype).contiguous()


def _apply_axes(x, matrices):
    # apply matrices[i] along spatial axis i of [B, C, D, H, W]
    for axis, M in zip((-3, -2, -1), matrices):
        x = torch.matmul(x.transpose(axis, -1), M.T).transpose(axis, -1)
    return x


class _SeparableLinear(torch.autograd.Function):
    """y = sum_k coefs[k] * (matrices[3k:3k+3] applied along the 3 spatial axes of x).

    A fixed linear map, so the backward is the transposed map applied to the gradient: nothing
    is saved but the small matrices."""

    @staticmethod
    def forward(ctx, x, coefs, *matrices):
        ctx.coefs = coefs
        ctx.save_for_backward(*matrices)
        return _combine(x, coefs, matrices, transpose=False)

    @staticmethod
    def backward(ctx, grad):
        return (_combine(grad, ctx.coefs, ctx.saved_tensors, transpose=True), None) + (None,) * len(ctx.saved_tensors)


def _combine(x, coefs, matrices, transpose):
    out = None
    for k, c in enumerate(coefs):
        mats = matrices[3 * k: 3 * k + 3]
        term = _apply_axes(x, [M.T for M in mats] if transpose else mats)
        term = term if c == 1 else c * term
        out = term if out is None else out + term
    return out


def _blur_axes(x, matrices, coefs=(1,)):
    return _SeparableLinear.apply(x, tuple(coefs), *matrices)


def gaussian_blur_3d(tensor, kernel_size, sigma):
    """icon_registration.losses.gaussian_blur(tensor, kernel_size, sigma, padding="same") for
    3D tensors and odd kernel_size."""
    return _blur_axes(tensor, [
        _pad_blur_matrix(n, kernel_size, sigma, "constant", tensor.device, tensor.dtype)
        for n in tensor.shape[2:]
    ])


def even_blur_3d(tensor, sigma):
    """fixed_point_carl.even_blur for 3D. even_pad = 2 * replicate - reflect is not separable
    on its own, but each of the two pads is, so the blur is the difference of two separable
    blurs."""
    kernel_size = 3 * sigma
    kernel_size += 1 - kernel_size % 2

    def mats(mode):
        return [_pad_blur_matrix(n, kernel_size, sigma, mode, tensor.device, tensor.dtype) for n in tensor.shape[2:]]
    return _blur_axes(tensor, mats("replicate") + mats("reflect"), coefs=(2, -1))


class Blur(fpc.Blur):
    """fixed_point_carl.Blur (no parameters) with the fast 3D even_blur."""

    def forward(self, A, B):
        self.identity_map.isIdentity = True
        phi = self.net(A, B)(self.identity_map)
        phi = even_blur_3d(phi, self.radius)
        field = self.as_function(phi - self.identity_map)

        def transform(coords):
            if hasattr(coords, "isIdentity") and coords.shape[1:] == phi.shape[1:]:
                return phi
            coords_reflected = coords - 2 * coords * (coords < 0) - 2 * (coords - 1) * (coords > 1)
            return coords + 2 * field(coords) - field(coords_reflected)
        return transform


class SquaredLNCC(icon.losses.LNCC):
    """The similarity uniCARL is trained with (unigradicon_train_parallel.SquaredLNCC), with the
    fast blur."""

    def blur(self, tensor):
        return gaussian_blur_3d(tensor, self.sigma * 4 + 1, self.sigma)

    def __call__(self, image_A, image_B):
        I = image_A
        J = image_B
        assert I.shape == J.shape, "The shape of image I and J should be the same."
        return torch.mean(
            1
            - ((self.blur(I * J) - (self.blur(I) * self.blur(J)))
            / torch.sqrt(
                (torch.relu(self.blur(I * I) - self.blur(I) ** 2) + 0.0001)
                * (torch.relu(self.blur(J * J) - self.blur(J) ** 2) + 0.0001)
            ))**2
        )


# ---------------------------------------------------------------------------------------------
# Network definition: icon_registration.unicarl.unigradicon_train_parallel.make_net
# (equivariantize=False) with every channel width multiplied by `width`, and without the
# training-time augmentation wrapper.
# ---------------------------------------------------------------------------------------------

def _unet(dimension, width):
    # networks.tallUNet2 with every channel count multiplied by width
    return networks.UNet2(
        5,
        [[2] + [c * width for c in (16, 32, 64, 256, 512)], [c * width for c in (16, 32, 64, 128, 256)]],
        dimension,
    )


def make_network(dimension=3, width=2):
    encoder_dim = 384 * width
    encoder = fpc.SomeDownsampleNoDilationNet(dimension=dimension, output_dim=encoder_dim)
    ts = fpc.AttentionFeaturizer(encoder, dimension=dimension)
    # AttentionRegistration reads its feature width from the module global fpc.MODEL_DIM (384)
    for m in ts.modules():
        if isinstance(m, fpc.AttentionRegistration):
            m.dim = encoder_dim

    ts = icon.network_wrappers.DownsampleNet(ts, dimension)
    for _ in range(3):
        ts = icon.TwoStepRegistration(
            Blur(ts, 21),
            icon.network_wrappers.DownsampleNet(carl.RotationFunctionFromVectorField(_unet(dimension, width)), dimension),
        )
    for _ in range(2):
        ts = icon.TwoStepRegistration(
            Blur(ts, 11),
            icon.network_wrappers.DownsampleNet(carl.RotationFunctionFromVectorField(_unet(dimension, width)), dimension),
        )
    ts = icon.network_wrappers.DownsampleNet(ts, dimension)
    ts = icon.TwoStepRegistration(
        Blur(ts, 8),
        carl.RotationFunctionFromVectorField(_unet(dimension, width)),
    )
    # The second full-resolution step, trained on top of the steps above (blur radius 4 on them).
    ts = icon.TwoStepRegistration(
        Blur(ts, 4),
        carl.RotationFunctionFromVectorField(_unet(dimension, width)),
    )
    net = icon.losses.GradientICONSparse(ts, SquaredLNCC(sigma=4), lmbda=1.5)
    net.assign_identity_map(input_shape)
    return net


def download_weights(weights_location):
    """Download the checkpoint to weights_location. Written to a temporary file and renamed only
    once the hash matches, so an interrupted or corrupt download is never loaded."""
    import hashlib
    import shutil
    import urllib.request
    os.makedirs(os.path.dirname(weights_location), exist_ok=True)
    partial = weights_location + ".download"
    sha256 = hashlib.sha256()
    print(f"Downloading {WEIGHTS_URL + WEIGHTS_NAME}")
    with open(partial, "wb") as out, urllib.request.urlopen(WEIGHTS_URL + WEIGHTS_NAME) as response:
        while chunk := response.read(1 << 24):
            sha256.update(chunk)
            out.write(chunk)
    if sha256.hexdigest() != WEIGHTS_SHA256:
        os.remove(partial)
        raise RuntimeError(f"Downloaded uniCARL-XL weights have the wrong sha256 ({sha256.hexdigest()})")
    shutil.move(partial, weights_location)


def checkpoint_unets(net):
    """Activation checkpointing for every UNet2 in net, so instance optimization fits in 24 GB
    with the second full-resolution step. The net runs in eval mode (BatchNorm reads its running
    statistics and the forward has no side effects), so recomputing the forward in the backward
    gives the same result. No effect without grad."""
    import torch.utils.checkpoint
    for m in net.modules():
        if type(m) is not networks.UNet2:
            continue

        def forward(x, y, plain=m.forward):
            if not torch.is_grad_enabled():
                return plain(x, y)
            return torch.utils.checkpoint.checkpoint(plain, x, y, use_reentrant=False)
        m.forward = forward
    return net


def get_unicarl():
    weights_location = os.path.join(WEIGHTS_DIR, WEIGHTS_NAME)
    if not os.path.exists(weights_location):
        print("Downloading pretrained uniCARL-XL model")
        download_weights(weights_location)
    print(f"Loading weights from {weights_location}")
    state = torch.load(weights_location, map_location="cpu")
    # The checkpoint is the state of the training network's regis_net, inside the two
    # augmentation wrappers (which have no parameters): keep the registration network proper.
    prefix = "netPsi.netPsi."
    state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    net = make_network()
    net.regis_net.load_state_dict(state, strict=True)
    net.to(config.device)
    net.eval()
    checkpoint_unets(net)
    return net


def preprocess(image, crop=CROP):
    """uniCARL's input normalization: reorient, crop constant borders (+ `crop` voxels),
    1st..99th percentile -> [0, 1]."""
    import itk
    image = itk.CastImageFilter[type(image), itk.Image[itk.F, 3]].New()(image)
    image = reorient(image)
    image = register.itk_crop_foreground(image, additional_crop_pixels=crop)
    arr = torch.tensor(np.array(image))
    min_ = register.quantile(arr, .01).item()
    max_ = register.quantile(arr, .99).item()
    image = itk.clamp_image_filter(image, Bounds=(min_, max_))
    return itk.shift_scale_image_filter(image, shift=-min_, scale=1 / (max_ - min_))


def pad_residual_to_extent(phi, image):
    """Extend the residual displacement field of a decomposed transform (decompose_icon_itk_transform) to cover all of
    `image`, by repeating its edge values.

    The residual lives on the network's grid, which covers only the cropped foreground. Outside its buffer ITK's
    DisplacementFieldTransform adds no displacement, so the transform would jump from affine + residual to the affine
    alone at the crop's edge. Padded, it keeps the residual's nearest value there and the affine part carries on.
    """
    import itk

    dimension = image.GetImageDimension()
    to_grid = phi.GetNthTransform(3)  # applied first: a point of `image` to the network's grid
    residual = itk.DisplacementFieldTransform[itk.D, dimension].cast(phi.GetNthTransform(2))
    field = residual.GetDisplacementField()
    array = itk.array_from_image(field)
    size = np.array(array.shape[:dimension][::-1])
    origin = np.array(field.GetOrigin())

    extent = image.GetLargestPossibleRegion().GetSize()
    corners = np.array([
        to_grid.TransformPoint(image.TransformIndexToPhysicalPoint([int(c * (n - 1)) for c, n in zip(corner, extent)]))
        for corner in np.ndindex(*(2,) * dimension)
    ])
    # one voxel beyond the corners, so that interpolation at the image's edge stays inside the buffer
    low = np.maximum(0, np.ceil(origin - corners.min(0)).astype(int) + 1)
    high = np.maximum(0, np.ceil(corners.max(0) - (origin + size - 1)).astype(int) + 1)
    padded = np.pad(array, [(lo, hi) for lo, hi in zip(low[::-1], high[::-1])] + [(0, 0)], mode="edge")

    padded_field = itk.image_from_array(np.ascontiguousarray(padded), is_vector=True)
    padded_field.SetOrigin(tuple(float(v) for v in origin - low))
    padded_field.SetSpacing(field.GetSpacing())
    padded_field.SetDirection(field.GetDirection())
    extended = itk.DisplacementFieldTransform[itk.D, dimension].New()
    extended.SetDisplacementField(padded_field)

    result = itk.CompositeTransform[itk.D, dimension].New()
    result.PrependTransform(phi.GetNthTransform(3))
    result.PrependTransform(extended)
    result.PrependTransform(phi.GetNthTransform(1))
    result.PrependTransform(phi.GetNthTransform(0))
    return result


def main():
    import itk
    import argparse
    parser = argparse.ArgumentParser(description="Register two images using uniCARL.")
    parser.add_argument("--fixed", required=True, type=str,
                         help="The path of the fixed image.")
    parser.add_argument("--moving", required=True, type=str,
                         help="The path of the moving image.")
    parser.add_argument("--transform_out", required=True,
                         type=str, help="The path to save the transform.")
    parser.add_argument("--warped_moving_out", required=False,
                        default=None, type=str, help="The path to save the warped image.")
    parser.add_argument("--io_iterations", required=False,
                         default="50", help="The number of IO iterations. Default is 50. Set to 'None' to disable IO.")
    args = parser.parse_args()

    net = get_unicarl()

    fixed = itk.imread(args.fixed)
    moving = itk.imread(args.moving)

    if args.io_iterations == "None":
        io_iterations = None
    else:
        io_iterations = int(args.io_iterations)

    phi_AB, phi_BA = icon_registration.itk_wrapper.register_pair(
        net,
        preprocess(moving),
        preprocess(fixed),
        finetune_steps=io_iterations)
    phi_AB = affine_decomposition.decompose_icon_itk_transform(phi_AB)
    phi_AB = pad_residual_to_extent(phi_AB, fixed)

    itk.transformwrite([phi_AB], args.transform_out)

    if args.warped_moving_out:
        moving, maybe_cast_back = maybe_cast(moving)
        interpolator = itk.LinearInterpolateImageFunction.New(moving)
        warped_moving_image = itk.resample_image_filter(
                moving,
                transform=phi_AB,
                interpolator=interpolator,
                use_reference_image=True,
                reference_image=fixed
                )
        warped_moving_image = maybe_cast_back(warped_moving_image)
        itk.imwrite(warped_moving_image, args.warped_moving_out)
