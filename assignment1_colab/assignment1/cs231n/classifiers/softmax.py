from builtins import range
import numpy as np
from random import shuffle
from past.builtins import xrange


def softmax_loss_naive(W, X, y, reg):
    loss = 0.0
    dW = np.zeros_like(W)

    num_classes = W.shape[1]
    num_train = X.shape[0]
    for i in range(num_train):
        scores = X[i].dot(W)
        scores -= np.max(scores)  # numeric stability
        exp_scores = np.exp(scores)
        probs = exp_scores / np.sum(exp_scores)

        loss -= np.log(probs[y[i]])

        # Gradient calculation
        for j in range(num_classes):
            # If class is correct class, subtract 1 from probability
            indicator = 1 if j == y[i] else 0
            dW[:, j] += (probs[j] - indicator) * X[i]

    # Average loss and gradient
    loss /= num_train
    dW /= num_train

    # Add regularization
    loss += reg * np.sum(W * W)
    dW += 2 * reg * W

    return loss, dW



def softmax_loss_vectorized(W, X, y, reg):
    num_train = X.shape[0]

    # Compute scores and normalize for numeric stability
    scores = X.dot(W)
    scores -= np.max(scores, axis=1, keepdims=True)

    # Compute softmax probabilities
    exp_scores = np.exp(scores)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    # Compute loss: average negative log likelihood of correct class
    correct_class_probs = probs[np.arange(num_train), y]
    loss = -np.sum(np.log(correct_class_probs)) / num_train
    loss += reg * np.sum(W * W)

    # Compute gradient
    dprobs = probs.copy()
    dprobs[np.arange(num_train), y] -= 1  # subtract 1 for correct classes
    dW = X.T.dot(dprobs) / num_train

    # Add regularization gradient
    dW += 2 * reg * W

    return loss, dW

