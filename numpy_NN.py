import numpy as np
import matplotlib.pyplot as plt

def relu(x):
    return np.maximum(0, x)

def softmax(x, axis=-1):
    e_x = np.exp(x-np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def dense(x, W, b):
    return x @ W + b

class NumPyModel:
    def __init__(self, npz_path):
        archive_order = ("b_dense_1", "h_dense", "x_dense_1",
            "b_dense_2", "x_dense_2", "b_dense_3",
            "x_dense_3", "x_dense_4", "x_dense_5", "x_dense_6", "out",)

        with np.load(npz_path) as data:
            self.weights = {name: (data[f"arr_{2 * i}"], data[f"arr_{2 * i + 1}"])
                for i, name in enumerate(archive_order)}


    def forward(self, mask, scores):
        mask = np.atleast_2d(mask)
        scores = np.atleast_2d(scores)
        batch_size = mask.shape[0]
        upper_mask = mask[:, :6]
        upper_sum = np.sum(scores[:, :6], axis=1, keepdims=True)
        b_x = np.concatenate([upper_mask, upper_sum], axis=-1)

        W, b = self.weights["b_dense_1"]
        b_x = relu(dense(b_x, W, b))
        W, b = self.weights["b_dense_2"]
        b_x = relu(dense(b_x, W, b))
        W, b = self.weights["b_dense_3"]
        b_x = softmax(dense(b_x, W, b), axis=-1)

        # Reshape and flatten leave the mask as (batch, 13).
        h = mask.reshape(mask.shape[0], 13)

        W, b = self.weights["h_dense"]
        h = relu(dense(h, W, b))

        W, b = self.weights["x_dense_1"]
        x = relu(dense(h, W, b))  # (batch, 128)
        W, b = self.weights["x_dense_2"]
        x = relu(dense(x, W, b))  # (batch, 256 - UPPER_BONUS)

        x = np.concatenate([x, b_x], axis=-1)  # (batch, 256)

        for name in ("x_dense_3", "x_dense_4", "x_dense_5", "x_dense_6"):
            W, b = self.weights[name]
            x = relu(dense(x, W, b))

        W, b = self.weights["out"]
        out = softmax(dense(x, W, b), axis=-1)

        return out


    def plot_evaluate_model(self, eval_data, num_samples):

        x_data = np.tile(np.linspace(0, 374, 375), (num_samples, 1))
        predicted_data = model.forward(*eval_data)

        for i in range(num_samples):
            # print(plot_input)
            # print(plot_input['mask'][i])
            # print(plot_input['scores'][i])
            #print(calculate_win_prob(np.array([predicted_data[i], predicted_data[i + 1]])))
            # plt.plot(plot_x_prob[i], plot_y_prob[i], '.k')
            # plt.plot(plot_x_prob[i+1], plot_y_prob[i+1], '.b')
            plt.plot(x_data[i], predicted_data[i], 'o')
            #plt.plot(x_data[i], predicted_data_tf[i], '.')
            # plt.plot(x_data[i+1], predicted_data[i+1], '-b')
            plt.show()

    def calculate_win_prob(P):
        n, nb = P.shape
        P = P / np.sum(P, axis=1, keepdims=True)  # normalize pdf
        cdf = np.cumsum(P, axis=1)  # calculate cdf with ties
        cdf_strict = np.pad(cdf[:, :-1], ((0, 0), (1, 0)), mode='constant', constant_values=0)
        out = np.zeros(n)
        for i in range(len(P)):
            # others = np.delete(cdf, i, axis=0) # remove current player
            others_strict = np.delete(cdf_strict, i, axis=0)  # remove current player

            # prod_others = np.prod(others, axis=0) # cdf of all players scoring lower than x
            prod_others_strict = np.prod(others_strict, axis=0)  # cdf of all players scoring lower than x

            wins_and_ties = P[i] * prod_others_strict
            out[i] = np.sum(wins_and_ties)
        out = out / np.sum(out)  # normalize output
        return out

def calculate_win_prob(P):
    n, nb = P.shape
    P = P / np.sum(P, axis=1, keepdims=True) #normalize pdf
    cdf = np.cumsum(P, axis=1) #calculate cdf with ties
    cdf_strict = np.pad(cdf[:,:-1], ((0,0),(1,0)), mode='constant', constant_values=0)
    out = np.zeros(n)
    for i in range(len(P)):
        #others = np.delete(cdf, i, axis=0) # remove current player
        others_strict = np.delete(cdf_strict, i, axis=0) # remove current player
          
        #prod_others = np.prod(others, axis=0) # cdf of all players scoring lower than x
        prod_others_strict = np.prod(others_strict, axis=0) # cdf of all players scoring lower than x

        wins_and_ties = P[i] * prod_others_strict
        out[i] = np.sum(wins_and_ties)

    out = out/np.sum(out) #normalize output
    return out

if __name__ == "__main__":
    model = NumPyModel("App\\NN_model_weights.npz")
    eval_data = [np.expand_dims([0, 0, 0, 0, 25, 30, 0, 0, 0, 0, 0, 0, 0, ], axis=-1), np.expand_dims([1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1], axis=-1)]
    print(np.shape(eval_data))
    model.plot_evaluate_model(np.array(eval_data), 1)

