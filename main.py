TASK = "pmdnet"  # "pmdnet" - маски зеркал, "moge2" - глубина


if __name__ == "__main__":
    if TASK == "pmdnet":
        from scripts.predict_pmdnet import predict
    elif TASK == "moge2":
        from scripts.predict_moge2 import predict
    else:
        raise ValueError('Неверное значение.')
    predict()
