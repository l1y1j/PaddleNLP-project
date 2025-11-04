import paddle

x = paddle.randn([4, 4], dtype="float32")
y = x.pow(2)
print("float32 pow ok:", y)

x = paddle.randn([4, 4], dtype="float16")
y = x.pow(2)
print("float16 pow ok:", y)
