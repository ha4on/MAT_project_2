import os
import sys
import argparse
import logging
import random
from math import sqrt, pi, exp

## shared random seed (dataset_proportion, cross-validation) for reproducible results ##
SEED = 42

## column names after load_raw_data drops the date ##
FEATURE_NAMES = ["avgT", "maxT", "minT", "avgH", "maxH", "minH", "power"]

## feature engineering : keep only the selected columns ##
def select_features(instances, features):
    if features is None:
        return instances
    idx = [FEATURE_NAMES.index(f) for f in features]
    return [[inst[i] for i in idx] for inst in instances]

## hyperparmeter tuning : changes proportion between normal data and abnormal data ##
def dataset_proportion(instances, labels, proportion):

    nRatio, aRatio = map(int, proportion.split(":"))

    ## class division ##
    nList = []
    aList = []
    for i in range(len(labels)):
        if labels[i] == 0:
            nList.append(i)
        else:
            aList.append(i)

    nCount = len(aList) * nRatio // aRatio

    ## random selection ##
    selected = set(random.sample(nList, nCount))

    newInstances = []
    newLabels = []
    for i in range(len(labels)):
        if labels[i] != 0 or i in selected:
            newInstances.append(instances[i])
            newLabels.append(labels[i])

    return newInstances, newLabels

def training(instances, labels):

    ## class division (nList = normal instances, aList = abnormal instances) ##
    nList = []
    aList = []

    for i in range(len(labels)):
        if labels[i] == 0:
            nList.append(instances[i])
        else:
            aList.append(instances[i])

    ## math ##
    def mean(inst):
        return sum(inst) / len(inst)

    def stdev(inst):
        avg = mean(inst)
        return sqrt(sum([(x-avg)**2 for x in inst]) / len(inst))

    ## making parameters for bell curve (you know the drill) ##
    nSum = []
    aSum = []
    for i in zip(*nList):
        nSum.append((mean(i), stdev(i)))
    for i in zip(*aList):
        aSum.append((mean(i), stdev(i)))

    ## for P(C=c) calculation ##
    C = ( len(nList) / len(labels), len(aList) / len(labels) )

    return (nSum, aSum, C)

def predict(instance, parameters):

    nP = parameters[0]
    aP = parameters[1]

    def gauss(x, mean, stdev):
        exponent = exp(-((x-mean)**2 / (2 * stdev**2)))
        return (1 / (sqrt(2 * pi) * stdev)) * exponent

    ## probability of instance being normal ##
    nAns = parameters[2][0]
    for i in range(len(nP)):
        m, st = map(float, nP[i])
        nAns *= gauss(instance[i], m, st)

    ## or else ##
    aAns = parameters[2][1]
    for i in range(len(aP)):
        m, st = map(float, aP[i])
        aAns *= gauss(instance[i], m, st)

    ## decision ##
    if nAns >= aAns:
        return 0
    else:
        return 1

def report(predictions, answers):
    if len(predictions) != len(answers):
        logging.error("The lengths of two arguments should be same")
        sys.exit(1)

    # accuracy
    correct = 0
    for idx in range(len(predictions)):
        if predictions[idx] == answers[idx]:
            correct += 1
    accuracy = round(correct / len(answers), 2) * 100

    # precision
    tp = 0
    fp = 0
    for idx in range(len(predictions)):
        if predictions[idx] == 1:
            if answers[idx] == 1:
                tp += 1
            else:
                fp += 1
    precision = round(tp / (tp + fp), 2) * 100

    # recall
    tp = 0
    fn = 0
    for idx in range(len(answers)):
        if answers[idx] == 1:
            if predictions[idx] == 1:
                tp += 1
            else:
                fn += 1
    recall = round(tp / (tp + fn), 2) * 100

    logging.info("accuracy: {}%".format(accuracy))
    logging.info("precision: {}%".format(precision))
    logging.info("recall: {}%".format(recall))

def load_raw_data(fname):
    instances = []
    labels = []
    with open(fname, "r") as f:
        f.readline()
        for line in f:
            tmp = line.strip().split(", ")
            tmp[1] = float(tmp[1])
            tmp[2] = float(tmp[2])
            tmp[3] = float(tmp[3])
            tmp[4] = float(tmp[4])
            tmp[5] = int(tmp[5])
            tmp[6] = int(tmp[6])
            tmp[7] = float(tmp[7])
            tmp[8] = int(tmp[8])
            tmp = tmp[1:]
            instances.append(tmp[:-1])
            labels.append(tmp[-1])
    return instances, labels

def run(train_file, test_file, features=None):
    # training phase
    instances, labels = load_raw_data(train_file)
    instances = select_features(instances, features)
    # instances, labels = dataset_proportion(instances, labels, proportion="8:1")
    logging.debug("instances: {}".format(instances))
    logging.debug("labels: {}".format(labels))
    parameters = training(instances, labels)

    # testing phase
    instances, labels = load_raw_data(test_file)
    instances = select_features(instances, features)
    predictions = []
    for instance in instances:
        result = predict(instance, parameters)

        if result not in [0, 1]:
            logging.error("The result must be either 0 or 1")
            sys.exit(1)

        predictions.append(result)
    
    # report
    report(predictions, labels)

def command_line_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--training", required=True, metavar="<file path to the training dataset>", help="File path of the training dataset", default="training.csv")
    parser.add_argument("-u", "--testing", required=True, metavar="<file path to the testing dataset>", help="File path of the testing dataset", default="testing.csv")
    parser.add_argument("-f", "--features", help="Comma-separated features to use (default: all). Choices: " + ",".join(FEATURE_NAMES), type=str, default=None)
    parser.add_argument("-l", "--log", help="Log level (DEBUG/INFO/WARNING/ERROR/CRITICAL)", type=str, default="INFO")

    args = parser.parse_args()
    return args

def main():
    args = command_line_args()
    logging.basicConfig(level=args.log)
    random.seed(SEED)

    features = None
    if args.features:
        features = [f.strip() for f in args.features.split(",")]
        for f in features:
            if f not in FEATURE_NAMES:
                logging.error("Unknown feature: {} (choose from {})".format(f, FEATURE_NAMES))
                sys.exit(1)
        logging.info("features: {}".format(features))

    if not os.path.exists(args.training):
        logging.error("The training dataset does not exist: {}".format(args.training))
        sys.exit(1)

    if not os.path.exists(args.testing):
        logging.error("The testing dataset does not exist: {}".format(args.testing))
        sys.exit(1)

    run(args.training, args.testing, features)

if __name__ == "__main__":
    main()
