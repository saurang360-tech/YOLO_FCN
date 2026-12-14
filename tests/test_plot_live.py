from plot_traning import ProgressTail


HEADER = "epoch,image,elapsed_seconds,mean_loss,class_error_pct\n"


def test_progress_tail_reads_new_complete_rows_and_handles_resume(tmp_path):
    path = tmp_path / "progress.csv"
    path.write_text(HEADER + "1,100,60,4.0,50\n1,200,61,3.9,49\n")
    tail = ProgressTail()
    assert tail.read(path)
    assert tail.count == 2
    assert not tail.read(path)

    with path.open("a") as handle:
        handle.write("2,100,1,3.5,48")
    assert not tail.read(path)  # The trainer has not finished writing this row.
    with path.open("a") as handle:
        handle.write("\n")
    assert tail.read(path)
    assert tail.count == 3
    assert tail.latest_epoch == 2
    assert tail.points[-1][0] > tail.points[-2][0]
    assert tail.epoch_end[2] == tail.points[-1][0]


def test_progress_tail_bounds_display_points(tmp_path):
    path = tmp_path / "progress.csv"
    rows = "".join(f"1,{image},{image},3.0,50\n" for image in range(1, 30))
    path.write_text(HEADER + rows)
    tail = ProgressTail(max_points=4)
    tail.read(path)
    assert tail.count == 29
    assert len(tail.points) <= 8
    assert tail.points[-1][0] == 29 / 60
