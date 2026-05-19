import numpy as np
import pathlib
from QStateMovie import load_movie, save_movie


def load_modify_save_qsm():
    demo_movie_input = pathlib.Path("S:/SoftwareTesting/testMovies/regularUCBmovie/2020-06-24_13_39_48_740.qsm")
    demo_movie_output = pathlib.Path.home() / "Documents" / "MATLAB" / "test_save_movie_works.qsm"

    data, metadata = load_movie(filename=demo_movie_input)

    print("Changing metadata...")
    metadata['experiment']['project'] = 'UCB? More like UCBJSON!'
    print("Saving updated movie...")

    save_movie(filename=demo_movie_output, data=data, metadata=metadata)


if __name__ == '__main__':
    load_modify_save_qsm()
