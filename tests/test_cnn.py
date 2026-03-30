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


def test_depthwise_then_pointwise_matches_channelwise_reference():
    from ml_masterclass.deep_learning.cnn import depthwise_separable_conv2d
    x = [[[1.,2.],[3.,4.]],[[5.,6.],[7.,8.]]]
    assert depthwise_separable_conv2d(x,[[[2.]],[[3.]]],[[1.,1.]],pad=0) == [[[17.,22.],[27.,32.]]]


def test_residual_skip_preserves_gradient_when_branch_is_zero():
    from ml_masterclass.deep_learning.resnet import residual_block_autograd
    from ml_masterclass.deep_learning.autograd import Value
    x = [Value(2.),Value(3.)]
    zeros = [[Value(0.),Value(0.)],[Value(0.),Value(0.)]]
    assert [v.data for v in residual_block_autograd(x,zeros,zeros)] == [2,3]
    sum(residual_block_autograd(x,zeros,zeros), Value(0.)).backward()
    assert [v.grad for v in x] == [1,1]


def test_cnn_classifies_two_synthetic_digit_patterns():
    from ml_masterclass.deep_learning.resnet import TinyPatternCNN
    zero = [[1.,1.,1.,1.],[1.,0.,0.,1.],[1.,0.,0.,1.],[1.,1.,1.,1.]]
    one = [[0.,1.,0.,0.] for _ in range(4)]
    model = TinyPatternCNN().fit([zero,one,zero,one],[0,1,0,1],epochs=300)
    assert model.predict([zero,one]) == [0,1]
