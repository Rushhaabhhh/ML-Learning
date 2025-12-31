from ml_masterclass.classical.svm import KernelSVM

def test_linear_and_rbf_kernels_classify_toy_data():
    line = [[-2.], [-1.], [1.], [2.]]
    assert KernelSVM(c=10., kernel="linear").fit(line, [0,0,1,1]).predict(line) == [0,0,1,1]
    xor = [[0.,0.], [0.,1.], [1.,0.], [1.,1.]]
    assert KernelSVM(c=10., kernel="rbf", gamma=1.).fit(xor, [0,1,1,0]).predict(xor) == [0,1,1,0]
