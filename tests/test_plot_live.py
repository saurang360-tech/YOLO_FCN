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


def test_plot_uses_forward_epochs_and_ignores_old_rollback_files(tmp_path, monkeypatch):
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
    (tmp_path / "rollback_events.csv").write_text("obsolete rollback data\n")
    monkeypatch.setattr(sys, "argv", ["plot_traning.py", "--output", str(tmp_path)])
    monkeypatch.setattr(plt, "show", lambda: None)
    animation = plot_traning.main()
    animation._draw_was_started = True
    loss_ax, map_ax = plt.gcf().axes
    assert list(loss_ax.lines[0].get_xdata()) == list(range(1, 7))
    assert list(loss_ax.lines[2].get_ydata()) == [3.1, 3.2, 3.3, 3.4, 3.5, 3.6]
    assert 'Selected retry checkpoint' not in [line.get_label() for line in loss_ax.lines]
    assert map_ax.get_xlabel() == 'Epoch'
    plt.close("all")


def test_plot_shows_validation_loss_and_map_by_epoch(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import plot_traning
    import sys

    plt.switch_backend('Agg')
    (tmp_path / 'progress.csv').write_text(HEADER + ''.join(
        f'{epoch},100,{epoch * 10},3.0,50\n' for epoch in range(1, 9)))
    (tmp_path / 'metrics.csv').write_text('epoch,phase,total,class_error_pct,map50\n' + ''.join(
        f'{epoch},train,3.0,50,\n{epoch},val,{epoch},50,0.01\n' for epoch in range(1, 9)))
    monkeypatch.setattr(sys, 'argv', ['plot_traning.py', '--output', str(tmp_path)])
    monkeypatch.setattr(plt, 'show', lambda: None)
    animation = plot_traning.main()
    animation._draw_was_started = True
    loss_ax, map_ax = plt.gcf().axes
    assert list(loss_ax.lines[2].get_xdata()) == list(range(1, 9))
    assert list(loss_ax.lines[2].get_ydata()) == list(range(1, 9))
    assert list(map_ax.lines[0].get_ydata()) == [1.] * 8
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
    monkeypatch.setattr(sys, 'argv', ['plot_traning.py', '--output', str(tmp_path)])
    monkeypatch.setattr(plt, 'show', lambda: None)
    animation = plot_traning.main()
    animation._draw_was_started = True
    assert list(plt.gcf().axes[0].lines[0].get_xdata()) == [1, 1.25, 1.5]
    assert list(plt.gcf().axes[0].lines[1].get_xdata()) == [1.25, 1.5]
    plt.close('all')


def test_old_rollback_history_does_not_rewind_plot(tmp_path, monkeypatch):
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
    assert list(ax.lines[0].get_xdata())[-2:] == [6, 7]
    assert 'Retry limit: best committed' not in [line.get_label() for line in ax.lines]
    plt.close('all')


def test_map_panel_converts_fraction_to_percent_keeps_zero_and_refreshes(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import plot_traning
    import sys

    plt.switch_backend('Agg')
    (tmp_path / 'progress.csv').write_text(HEADER + '1,100,10,3.0,67\n')
    path = tmp_path / 'metrics.csv'
    path.write_text('epoch,phase,total,class_error_pct,map50\n'
                    '1,train,3.0,67,\n1,val,3.0,67,0\n')
    monkeypatch.setattr(sys, 'argv', ['plot_traning.py', '--output', str(tmp_path)])
    monkeypatch.setattr(plt, 'show', lambda: None)
    animation = plot_traning.main()
    animation._draw_was_started = True
    ax = plt.gcf().axes[1]
    line = next(line for line in ax.lines if line.get_label() == 'Validation mAP@0.5')
    assert list(line.get_ydata()) == [0.]
    # Missing mAP stays missing. New values appear without restarting the plot.
    with path.open('a') as handle:
        handle.write('1,val,2.9,66,\n1,val,2.8,65,0.00006142365\n')
    animation._func(None)
    assert list(line.get_ydata()) == [0., 0.006142365]
    assert 0 < ax.get_ylim()[1] < .1
    assert '0.00614%' in ax.get_title()
    plt.close('all')
