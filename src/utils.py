def format_timestamp(seconds):

    # Convert seconds into centiseconds
    total = max(0, round(seconds * 100))

    hours, remainder = divmod(total, 360000)

    minutes, remainder = divmod(remainder, 6000)

    seconds, centiseconds = divmod(remainder, 100)

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:02d}."
        f"{centiseconds:02d}"
    )