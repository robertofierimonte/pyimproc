from typing import Literal

import numpy as np
from numpy.typing import NDArray


def conv2d(
    input: NDArray[np.floating], 
    kernel: NDArray[np.floating],
    strides: tuple[int, int] = (1, 1),
    padding: Literal["valid", "same", "reflect", "replicate"] = "valid"
) -> NDArray[np.float64]:
    """
    Perform a 2D convolution operation on the input array using the specified kernel.

    Parameters:
    - input: A 2D numpy array representing the input image or feature map.
    - kernel: A 2D numpy array representing the convolution kernel (filter).
    - strides: A tuple indicating the stride of the convolution operation.
    - padding: A string indicating the type of padding to apply. 
               Options are "valid", "same", "reflect", or "replicate".

    Returns:
    - A 2D numpy array containing the result of the convolution operation.
    """
    # Validate arguments
    if input.ndim not in (2, 3): 
        raise ValueError("Input must be a 2D or 3D array.")
    if input.ndim == 3 and input.shape[2] != 1:
        raise ValueError("If input is 3D, the third dimension must be 1 (grayscale image).")
    if kernel.ndim != 2:
        raise ValueError("Kernel must be a 2D array.")
    if strides[0] <= 0 or strides[1] <= 0:
        raise ValueError("Strides must be positive integers.")
    if padding not in ["valid", "same", "reflect", "replicate"]:
        raise ValueError("Padding must be one of 'valid', 'same', 'reflect', or 'replicate'.")
    
    if input.ndim == 3:
        input = input[:, :, 0]  # Convert to 2D if it's a single-channel image

    if padding == "same":
        pad_h = (kernel.shape[0] - 1) // 2
        pad_w = (kernel.shape[1] - 1) // 2
        input_padded = np.pad(input, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=0)

        OW = int((input.shape[0] + 2 * pad_h - kernel.shape[0]) / strides[0]) + 1
        OH = int((input.shape[1] + 2 * pad_w - kernel.shape[1]) / strides[1]) + 1

    elif padding == "valid":
        input_padded = input

        OW = int((input.shape[0] - kernel.shape[0]) / strides[0]) + 1
        OH = int((input.shape[1] - kernel.shape[1]) / strides[1]) + 1

    elif padding == "reflect":
        raise NotImplementedError("Reflect padding is not implemented yet.")

    else: # padding == "replicate"
        raise NotImplementedError("Replicate padding is not implemented yet.")
    
    output = np.zeros((OH, OW), dtype=np.float64)

    for i in range(OH):
        for j in range(OW):
            output[i, j] = np.tensordot(
                input_padded[
                    i * strides[0]:i * strides[0] + kernel.shape[0] ,
                    j * strides[1]:j * strides[1] + kernel.shape[1]
                ], 
                np.flip(kernel),
            )
    
    return output


def filt2d(
    input: NDArray[np.floating], 
    kernel: NDArray[np.floating], 
    padding: Literal["valid", "same", "reflect", "replicate"] = "same"
)-> NDArray[np.float64]:
    """
    Perform a 2D filtering operation on the input array using the specified kernel.

    Parameters:
    - input: A 2D numpy array representing the input image or feature map.
    - kernel: A 2D numpy array representing the filter kernel.
    - padding: A string specifying the padding mode. Options are "valid", "same", "reflect", or "replicate".

    Returns:
    - A 2D numpy array containing the result of the filtering operation.
    """
    return conv2d(input, np.flip(kernel), padding=padding)