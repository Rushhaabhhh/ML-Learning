import pytest
from ml_masterclass.deep_learning.cnn import conv2d_backward, conv2d_forward

def test_kernel_gradient_matches_finite_difference_with_stride_and_padding():
    image = [[1.,2.,3.],[2.,0.,1.],[0.,1.,4.]]
    kernel = [[.2,.1],[.3,.4]]
    output = conv2d_forward(image,kernel,stride=2,pad=1)
    _, weights, bias = conv2d_backward(image,kernel,[[1.]*len(row) for row in output],stride=2,pad=1)
    eps = 1e-5
    def total(w):
        return sum(map(sum,conv2d_forward(image,[[w,.1],[.3,.4]],stride=2,pad=1)))
    assert weights[0][0] == pytest.approx((total(.2+eps)-total(.2-eps))/(2*eps))
    assert bias == 4


def test_pooling_and_flatten_orders():
    from ml_masterclass.deep_learning.cnn import avg_pool2d, max_pool2d, global_avg_pool2d, flatten2d
    x = [[1.,3.],[5.,7.]]
    assert max_pool2d(x) == [[7.]]
    assert avg_pool2d(x) == [[4.]]
    assert global_avg_pool2d(x) == 4.
    assert flatten2d(x) == [1.,3.,5.,7.]
