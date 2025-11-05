import numpy as np
import pandas as pd

def get_matrix(url):
    """Getting matrix from the url
    
    Args:
        url: path or url to the CSV
    
    Returns:
        matrix: pivot table of user ID's, movie ID's and rating with shape (n_users, n_items)
    """

    df = pd.read_csv(url)
    matrix = df.pivot_table(index='userId', columns='movieId', values='rating').to_numpy()

    return matrix

def normalization(a,b):
    """ Normalization function to find non NaN values
    
    Args: 
        a: rating array of user A,
        b: rating array of user B
    
    Returns:
        tuple: two aligned arrays containing only the values where both users have non-NaN ratings
    """
    mask = ~np.isnan(a) & ~np.isnan(b)

    return a[mask] , b[mask]

def cosine_similarity_nan(a, b):
    """Compute cosine similarity between two users with NaN handling
    
    Args:
        a: rating array of user A
        b: rating array of user B
    
    Returns:
        float: cosine similarity value between [-1; 1]
    """
    a, b = normalization(a, b)

    if len(a) == 0 and len(b) == 0:
        return np.nan
    elif np.sum(a) == 0 or np.sum(b) == 0:
        return 0
    
    sim = (np.sum(a*b))/((np.sum(a**2)**0.5)*(np.sum(b**2)**0.5))
    
    return sim

def top_similarities(array, user_index, k, film_index=None):
    """ Find top-k similar users (or items)

    Args:
        array: list of user and their ratings
        user_index: user id to find similar to him
        k: number of most similar users
        film_index: index of film that wasn't evaluated

    Returns:
        tuple: indices: indices of top-k similar users/items.
               similarities: cosine similarity values.
    """
    sim_arr = []
    indices = []

    for neighb_ind in range(len(array)):
        if neighb_ind == user_index:
            continue
        elif film_index is not None:
            if np.isnan(array[neighb_ind][film_index]):
                continue
        sim_arr.append(cosine_similarity_nan(array[user_index], array[neighb_ind]))
        indices.append(neighb_ind)

    sim_arr = np.array(sim_arr)
    indices = np.array(indices)

    neighb_arr = np.argsort(sim_arr)[::-1][:k]

    return indices[neighb_arr], sim_arr[neighb_arr]

def UBCF(array, user_index, k=2):
    """User-Based Collaborative Filtering — predicts missing user ratings based on similar users

    Args:
        array: 2D user-item rating matrix with NaN for missing ratings.
        user_index: index of the target user whose ratings will be predicated
        k: number of top similar users

    Returns: 
        None: modifies the input matrix
    """
    no_rating_indicies = np.asarray(np.isnan(array[user_index])).nonzero()
    
    for film_index in no_rating_indicies[0]:
        rating_arr = []
        neighb_arr, sim_arr = top_similarities(array, user_index, k, film_index)
    
        for neighb_ind in neighb_arr:
            rating_arr.append(array[neighb_ind][film_index])
    
        array[user_index][film_index] = round(np.sum(sim_arr*rating_arr)/np.sum(np.abs(sim_arr)),2)

def IBCF(array, user_index, k=2):
    """Item-Based Collaborative Filtering — predicts missing user ratings based on similar items

    Args:
        array: 2D user-item rating matrix with NaN for missing ratings.
        user_index: index of the target user whose ratings will be predicated
        k: number of top similar users

    Returns: 
        None: modifies the input matrix
    """
    no_rating_indicies = np.asarray(np.isnan(array[user_index])).nonzero()

    for non_rated_ind in no_rating_indicies[0]:
        neighb_arr, sim_arr = top_similarities(array.T, non_rated_ind, k, film_index=user_index)
        rating_arr = []

        for neighb_ind in neighb_arr:
            rating_arr.append(array[user_index][neighb_ind])

        array[user_index][non_rated_ind] = round(np.sum(sim_arr*rating_arr)/np.sum(sim_arr),1)

if __name__ == "__main__":
    matrix = get_matrix('data/ratings_subset.csv')
    print('='*25+" UBCF "+'='*25)
    UBCF(array=matrix, user_index=3, k=5)
    print(matrix[3])
    print('='*25+" IBCF "+'='*25)
    IBCF(array=matrix, user_index=0, k=5)
    print(matrix[0])