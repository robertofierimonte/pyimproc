import numpy as np
from numpy.typing import NDArray


def _is_power_of_two(n: int) -> bool:
    """
    Check if a number is a power of two.

    Parameters:
    - n: An integer to check.

    Returns:
    - True if n is a power of two, False otherwise.
    """
    return n > 0 and (n & (n - 1)) == 0


def _next_power_of_two(n: int) -> int:
    """
    Calculate the next power of two greater than or equal to n.

    Parameters:
    - n: An integer.

    Returns:
    - The next power of two greater than or equal to n.
    """
    if n < 1:
        raise ValueError("Input must be a positive integer.")

    return 1 << (n - 1).bit_length()


def _unpad_array(input: NDArray[np.number], original_shape: tuple[int] | tuple[int, int]) -> NDArray[np.number]:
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


def _bit_reverse_permute(input: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """
    Perform a bit-reversal permutation on the input array.

    Parameters:
    - input: A 1D numpy array representing the input signal.

    Returns:
    - A 1D numpy array containing the bit-reversed permuted input.
    """
    # Validate arguments
    n = input.shape[0]
    if n == 0 or not _is_power_of_two(n):
        raise ValueError("Input length must be a power of two and greater than zero.")

    # Initialise ouput
    output = np.zeros(n, dtype=input.dtype)

    num_bits = int(np.log2(n))    
    for i in range(n):
        reversed_index = int('{:0{width}b}'.format(i, width=num_bits)[::-1], 2)
        output[reversed_index] = input[i]

    return output


def _fft1d_radix2(input: NDArray[np.number]) -> NDArray[np.complex128]:
    """
    Compute the 1D FFT using the radix-2 Cooley-Tukey algorithm.

    The FFT is computed by recursively dividing the input into smaller 
    parts and combining the results. This implementation is breadth-first 
    and uses an in-place algorithm to minimize memory usage.

    Parameters:
    - input: A 1D numpy array representing the input signal.

    Returns:
    - A 1D numpy array containing the FFT of the input signal.
    """
    n = input.shape[0]
    input_permuted = _bit_reverse_permute(input.astype(np.complex128))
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


def _fft1d_bluestein(input: NDArray[np.number]) -> NDArray[np.complex128]:
    """
    Compute the 1D FFT using Bluestein's algorithm.

    Bluestein's algorithm allows for the computation of the FFT for input sizes
    that are not powers of two by transforming the problem into a convolution.

    Parameters:
    - input: A 1D numpy array representing the input signal.

    Returns:
    - A 1D numpy array containing the FFT of the input signal.
    """
    def _ifft1d_radix2(input: NDArray[np.complex128]) -> NDArray[np.complex128]:
        n = input.shape[0]
        input_conj = np.conjugate(input)
        inverse_fft = _fft1d_radix2(input_conj)
        return np.conjugate(inverse_fft) / n
    
    n = input.shape[0]
    chirp = np.exp(-1j * np.pi * (np.arange(n) % (2 * n)) ** 2 / n)
    a = input * chirp
    b = np.conjugate(chirp)
    m = _next_power_of_two(2 * n - 1)
    a_padded = np.zeros(m, dtype=np.complex128)
    b_padded = np.zeros(m, dtype=np.complex128)
    a_padded[:n] = a
    b_padded[:n] = b
    b_padded[m - n + 1:] = b[1:n][::-1]
    A = _fft1d_radix2(a_padded)
    B = _fft1d_radix2(b_padded)
    C = A * B
    c = _ifft1d_radix2(C)
    return c[:n] * chirp


def fft1d(input: NDArray[np.number], n: int = None) -> NDArray[np.complex128]:
    """
    Compute the 1D Fast Fourier Transform of the input array.

    Parameters:
    - input: A 1D numpy array representing the input signal.
    - n: The length of the FFT. If None, the length of the input array is used.

    Returns:
    - A 1D numpy array containing the FFT of the input signal.
    """
    # Validate arguments
    if input.ndim != 1:
        raise ValueError("Input must be a 1D array.")
    
    if n is None:
        n = input.shape[0]
    elif n == 0:
        raise ValueError("Input array must not be empty.")
    
    x = np.zeros(n, dtype=np.complex128)
    m = min(n, input.shape[0])
    x[:m] = input[:m].astype(np.complex128)
    
    if _is_power_of_two(n):
        return _fft1d_radix2(x)
    else:
        return _fft1d_bluestein(x)


def ifft1d(input: NDArray[np.complex128], n: int = None) -> NDArray[np.complex128]:
    """
    Compute the inverse 1D Fast Fourier Transform of the input array.

    Parameters:
    - input: A 1D numpy array representing the input frequency domain signal.
    - n: The length of the inverse FFT. If None, the length of the input array is used.

    Returns:
    - A 1D numpy array containing the inverse FFT of the input signal.
    """
    # Validate arguments
    if input.ndim != 1:
        raise ValueError("Input must be a 1D array.")
    
    if n is None:
        n = input.shape[0]
    
    if n == 0:
        raise ValueError("Input array must not be empty.")
    
    input_conj = np.conjugate(input)
    inverse_fft = fft1d(input_conj, n)
    return np.conjugate(inverse_fft) / n


def fft2d(input: NDArray[np.float32], s: tuple[int, int] = None) -> NDArray[np.complex128]:
    """
    Compute the 2D Fast Fourier Transform of the input array.

    Parameters:
    - input: A 2D numpy array representing the input image or feature map.
    - s: The shape of the output FFT. If None, the shape of the input array is used.

    Returns:
    - A 2D numpy array containing the FFT of the input image.
    """
    if s is None:
        s = input.shape
    else:
        if len(s) != 2:
            raise ValueError("Shape s must be a tuple of two integers.")
        m = (min(s[0], input.shape[0]), min(s[1], input.shape[1]))
    
    rows_transformed = np.array([fft1d(row, n=m[1]) for row in input])
    cols_transformed = np.array([fft1d(col, n=m[0]) for col in rows_transformed.T]).T
    
    return cols_transformed


def ifft2d(input: NDArray[np.complex128], s: tuple[int, int] = None) -> NDArray[np.complex128]:
    """
    Compute the inverse 2D Fast Fourier Transform of the input array.

    Parameters:
    - input: A 2D numpy array representing the input frequency domain image.
    - s: The shape of the output inverse FFT. If None, the shape of the input array is used.

    Returns:
    - A 2D numpy array containing the inverse FFT of the input image.
    """
    if s is None:
        s = input.shape
    else:
        if len(s) != 2:
            raise ValueError("Shape s must be a tuple of two integers.")
        m = (min(s[0], input.shape[0]), min(s[1], input.shape[1]))

    rows_transformed = np.array([ifft1d(row, n=m[1]) for row in input])

    cols_transformed = np.array([ifft1d(rows_transformed[:, col], n=m[0]) for col in range(input.shape[1])]).T

    return cols_transformed

