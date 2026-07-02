import numpy as np
from numpy.typing import NDArray


def _pad_array(input: NDArray[np.number]) -> NDArray[np.number]:
    """
    Pad the input array with zeros to the next power of two dimensions.

    Parameters:
    - input: A 1D or 2D numpy array representing the input image or feature map.

    Returns:
    - A numpy array containing the padded input.
    """
    if input.ndim < 1 or input.ndim > 2:
        raise ValueError("Input must be a 1D or 2D array.")

    # Calculate the next power of two for height and (potentially) width
    h = input.shape[0]
    new_h = 1 << (h - 1).bit_length()  # Shift left to find the next power of two

    if input.ndim == 2:
        w = input.shape[1]
        new_w = 1 << (w - 1).bit_length()  # Shift left to find the next power of two
        padded_input = np.zeros((new_h, new_w), dtype=input.dtype)
        padded_input[:h, :w] = input
    else:
        padded_input = np.zeros(new_h, dtype=input.dtype)
        padded_input[:h] = input
    
    return padded_input


def _unpad_array(input: NDArray[np.number], original_shape: tuple[int, int]) -> NDArray[np.number]:
    """
    Unpad the input array to its original dimensions.

    Parameters:
    - input: A 1D or 2D numpy array representing the padded input.
    - original_shape: A tuple representing the original shape of the input.

    Returns:
    - A numpy array containing the unpadded input.
    """
    if input.ndim < 1 or input.ndim > 2:
        raise ValueError("Input must be a 1D or 2D array.")
    
    if len(original_shape) != input.ndim:
        raise ValueError("Original shape must match the number of dimensions of the input.")

    return input[:original_shape[0], :original_shape[1]] if input.ndim == 2 else input[:original_shape[0]]


def _bit_reverse_permute(input: NDArray[np.complex64]) -> NDArray[np.complex64]:
    """
    Perform a bit-reversal permutation on the input array.

    Parameters:
    - input: A 1D numpy array representing the input signal.

    Returns:
    - A 1D numpy array containing the bit-reversed permuted input.
    """
    # Validate arguments
    n = input.shape[0]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("Input length must be a power of two and greater than zero.")

    # Initialise ouput
    output = np.zeros(n, dtype=input.dtype)

    num_bits = int(np.log2(n))    
    for i in range(n):
        reversed_index = int('{:0{width}b}'.format(i, width=num_bits)[::-1], 2)
        output[reversed_index] = input[i]
    return output


def fft1d(input: NDArray[np.number]) -> NDArray[np.complex64]:
    """
    Compute the 1D Fast Fourier Transform of the input array.

    The FFT is computed using the Cooley-Tukey algorithm, 
    which recursively divides the input into smaller parts and 
    combines the results. This implementation is breadth-first 
    and uses an in-place algorithm to minimize memory usage.

    Parameters:
    - input: A 1D numpy array representing the input signal.

    Returns:
    - A 1D numpy array containing the FFT of the input signal.
    """
    # Validate arguments
    if input.ndim != 1:
        raise ValueError("Input must be a 1D array.")
    
    input_padded = _pad_array(input)
    n = input_padded.shape[0]
    if n == 0:
        raise ValueError("Input array must not be empty.")
    
    input_permuted = _bit_reverse_permute(input_padded.astype(np.complex64))
    n_stages = int(np.log2(n))
    for stage in range(n_stages):
        m = 2 ** (stage + 1)
        w_m = np.exp(-2j * np.pi / m)

        for k in range(0, n, m):
            w = 1.0
            for j in range(m // 2):
                t = w * input_permuted[k + j + m // 2]
                u = input_permuted[k + j]
                input_permuted[k + j] = u + t
                input_permuted[k + j + m // 2] = u - t
                w *= w_m
    
    return input_permuted


def ifft1d(input: NDArray[np.complex64]) -> NDArray[np.float32]:
    """
    Compute the inverse 1D Fast Fourier Transform of the input array.

    Parameters:
    - input: A 1D numpy array representing the input frequency domain signal.

    Returns:
    - A 1D numpy array containing the inverse FFT of the input signal.
    """
    # Validate arguments
    if input.ndim != 1:
        raise ValueError("Input must be a 1D array.")
    
    n = input.shape[0]
    if n == 0:
        raise ValueError("Input array must not be empty.")
    
    input_conj = np.conjugate(input)
    inverse_fft = fft1d(input_conj)
    return np.conjugate(inverse_fft) / n


def fft2d(input: NDArray[np.float32]) -> NDArray[np.complex64]:
    """
    Compute the 2D Fast Fourier Transform of the input array.

    Parameters:
    - input: A 2D numpy array representing the input image or feature map.

    Returns:
    - A 2D numpy array containing the FFT of the input image.
    """
    rows_transformed = np.array([fft1d(row) for row in input])
    cols_transformed = np.array([fft1d(rows_transformed[:, col]) for col in range(input.shape[1])]).T
    return cols_transformed


def ifft2d(input: NDArray[np.complex64]) -> NDArray[np.float32]:
    """
    Compute the inverse 2D Fast Fourier Transform of the input array.

    Parameters:
    - input: A 2D numpy array representing the input frequency domain image.

    Returns:
    - A 2D numpy array containing the inverse FFT of the input image.
    """
    ...
