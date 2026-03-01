import models
import utils


def evaluate_model(config):
    if config.feature_method == 'o':
        import extract_feats.opensmile as of
        x_train, x_test, y_train, y_test = of.load_feature(config, train=True)
    elif config.feature_method == 'l':
        import extract_feats.librosa as lf
        x_train, x_test, y_train, y_test = lf.load_feature(config, train=True)
    
    model = models.load(config)
    accuracy = model.evaluate(x_test, y_test)
    return accuracy


if __name__ == '__main__':
    config = utils.parse_opt()
    evaluate_model(config)
