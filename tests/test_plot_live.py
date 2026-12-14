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


def test_rollback_plot_marks_discarded_epochs_red(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import plot_traning
    import sys

    plt.switch_backend("Agg")

    progress = tmp_path / "progress.csv"
    progress.write_text(
        "epoch,image,elapsed_seconds,mean_loss,class_error_pct\n"
        + "".join(f"{epoch},100,{epoch * 10},3.0,50\n" for epoch in range(1, 7))
    )
    metrics = tmp_path / "metrics.csv"
    metrics.write_text(
        "epoch,phase,total,class_error_pct\n"
        + "".join(f"{epoch},train,{3 + epoch / 10},50\n"
                  f"{epoch},val,{3 + epoch / 10},50\n" for epoch in range(1, 7))
    )
    (tmp_path / "rollback_events.csv").write_text(
        "trigger_epoch,best_epoch,start_epoch,end_epoch,best_val,learning_rate_before,learning_rate_after\n"
        "6,1,2,6,3.1,0.001,0.001\n"
    )
    monkeypatch.setattr(sys, "argv", ["plot_traning.py", "--output", str(tmp_path)])
    monkeypatch.setattr(plt, "show", lambda: None)
    animation = plot_traning.main()
    animation._draw_was_started = True
    ax = plt.gcf().axes[0]
    assert list(ax.lines[0].get_ydata())[0] == 3.1  # Kept first epoch.
    assert all(value != value for value in list(ax.lines[0].get_ydata())[1:])
    assert list(ax.lines[1].get_ydata())[1] == 3.2  # Discarded epoch in red.
    assert len(ax.lines[4].get_xdata()) == 5  # Five discarded validation dots.
    selected = next(line for line in ax.lines if line.get_label() == 'Selected retry checkpoint')
    assert list(selected.get_ydata()) == [3.1]
    assert selected.get_color() == 'orange'
    plt.close("all")


def test_plot_keeps_prefix_and_marks_selected_window_point_orange(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import plot_traning
    import sys

    plt.switch_backend('Agg')
    (tmp_path / 'progress.csv').write_text(HEADER + ''.join(
        f'{epoch},100,{epoch * 10},3.0,50\n' for epoch in range(1, 9)))
    (tmp_path / 'metrics.csv').write_text('epoch,phase,total,class_error_pct\n' + ''.join(
        f'{epoch},train,3.0,50\n{epoch},val,{epoch},50\n' for epoch in range(1, 9)))
    (tmp_path / 'rollback_events.csv').write_text(
        'trigger_epoch,best_epoch,start_epoch,end_epoch,selected_epoch,selected_val\n'
        '6,1,4,6,3,3\n')
    monkeypatch.setattr(sys, 'argv', ['plot_traning.py', '--output', str(tmp_path)])
    monkeypatch.setattr(plt, 'show', lambda: None)
    animation = plot_traning.main()
    animation._draw_was_started = True
    for ax in plt.gcf().axes:
        selected = next(line for line in ax.lines if line.get_label() == 'Selected retry checkpoint')
        assert len(selected.get_ydata()) == 1
        assert selected.get_color() == 'orange'
    ax = plt.gcf().axes[0]
    assert list(ax.lines[0].get_ydata())[:3] == [3., 3., 3.]
    assert all(x != x for x in list(ax.lines[0].get_ydata())[3:6])
    assert list(ax.lines[0].get_xdata())[-3:] == [3, 4, 5]  # Root plus retried epochs.
    assert len(ax.lines[4].get_xdata()) == 3
    plt.close('all')


def test_live_plot_uses_fraction_of_epoch_instead_of_vertical_line(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import plot_traning
    import sys

    plt.switch_backend('Agg')
    (tmp_path / 'progress.csv').write_text(
        'epoch,image,elapsed_seconds,mean_loss,class_error_pct,total_images\n'
        '1,1000,10,3.0,50,1000\n2,250,12,2.9,49,1000\n2,500,14,2.8,48,1000\n')
    (tmp_path / 'metrics.csv').write_text(
        'epoch,phase,total,class_error_pct\n1,train,3.0,50\n')
    (tmp_path / 'rollback_events.csv').write_text('trigger_epoch,best_epoch,start_epoch,end_epoch\n')
    monkeypatch.setattr(sys, 'argv', ['plot_traning.py', '--output', str(tmp_path)])
    monkeypatch.setattr(plt, 'show', lambda: None)
    animation = plot_traning.main()
    animation._draw_was_started = True
    assert list(plt.gcf().axes[0].lines[2].get_xdata()) == [1, 1.25, 1.5]
    plt.close('all')


def test_retry_limit_is_black_and_does_not_rewind_next_branch(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import plot_traning
    import sys

    plt.switch_backend('Agg')
    (tmp_path / 'progress.csv').write_text(HEADER + ''.join(
        f'{epoch},100,{epoch * 10},3.0,50\n' for epoch in range(1, 8)))
    (tmp_path / 'metrics.csv').write_text('epoch,phase,total,class_error_pct\n' + ''.join(
        f'{epoch},train,3.0,50\n{epoch},val,{epoch},50\n' for epoch in range(1, 8)))
    (tmp_path / 'rollback_events.csv').write_text(
        'trigger_epoch,best_epoch,start_epoch,end_epoch,selected_epoch,selected_val,kind\n'
        '6,1,4,6,3,3,give_up\n')
    monkeypatch.setattr(sys, 'argv', ['plot_traning.py', '--output', str(tmp_path)])
    monkeypatch.setattr(plt, 'show', lambda: None)
    animation = plot_traning.main()
    animation._draw_was_started = True
    ax = plt.gcf().axes[0]
    black = next(line for line in ax.lines if line.get_label() == 'Retry limit: best committed')
    assert list(black.get_xdata()) == [6] and list(black.get_ydata()) == [3]
    assert black.get_color() == 'black'
    assert list(ax.lines[0].get_xdata())[-2:] == [6, 7]
    plt.close('all')
