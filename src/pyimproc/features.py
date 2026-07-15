import numpy as np
from numpy.typing import NDArray

from pyimproc.convolution import conv2d, filt2d


_SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
_SOBEL_Y = [[-1, -2, -1], [0, 0, 0]], [1, 2, 1]
_SCHARR_X = [[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]]
_SCHARR_Y = [[-3, -10, -3], [0, 0, 0], [3, 10, 3]]


def sobel(
    input: NDArray[np.floating], 
    dx: bool, 
    dy: bool,
    ksize: int = 3
) -> NDArray[np.float64]:
    pass


def gabor() -> np.ndarray:
    pass


def scharr() -> np.ndarray:
    pass


def laplacian() -> np.ndarray:
    pass


def canny(
    input: NDArray[np.floating], 
    threshold1: float,
    threshold2: float,
    aperture_size: int = 3,
    L2gradient: bool = False
) -> NDArray[np.float64]:
    """
    Perform Canny edge detection on the input image.

    Parameters:
    - input: A 2D numpy array representing the input image.
    - threshold1: The first threshold for the hysteresis procedure.
    - threshold2: The second threshold for the hysteresis procedure.
    - aperture_size: The size of the Sobel kernel used for gradient calculation (default is 3).
    - L2gradient: A boolean indicating whether to use a more accurate L2 norm for gradient magnitude (default is False).

    Returns:
    - A 2D numpy array containing the edges detected in the input image.
    """
    pass
    


def hough() -> np.ndarray:
    pass


def harris() -> np.ndarray:
    pass