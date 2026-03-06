
# MIT License

# Copyright (c) 2020 Joseph Auckley, Matthew O'Kelly, Aman Sinha, Hongrui Zheng

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import pathlib
import argparse

import cv2
import math
import numpy as np
import shapely.geometry as shp
import matplotlib.pyplot as plt

cities = [
    "new_york", "london", "tokyo", "sao_paulo", "abu_dhabi",
    "paris", "los_angeles", "shanghai", "sydney", "berlin",
    "singapore", "mexico_city", "rome", "cape_town", "beijing",
    "toronto", "madrid", "seoul", "buenos_aires", "istanbul",
    "chicago", "hong_kong", "amsterdam", "cairo", "san_francisco",
    "barcelona", "mumbai", "montreal", "vienna", "nairobi",
    "bangkok", "lisbon", "vancouver", "doha", "stockholm",
    "jakarta", "dublin", "santiago", "kuala_lumpur", "prague",
    "edmonton", "warsaw", "manila", "athens", "taipei",
    "budapest", "ankara", "brussels", "oslo", "venice",
    "copenhagen", "luxembourg", "helsinki", "zagreb", "reykjavik",
]


def create_track(CHECKPOINTS=12, TRACK_RADIUS=6.0, TRACK_DETAIL_STEP=0.1, TRACK_TURN_RATE=4 * np.pi,
                 threshold=0.1,
                 min_width=1.2, max_width=2.00):

    start_alpha = 0.0

    # Create checkpoints
    checkpoints = []
    straight_line_length = 1.0
    min_radius_seg = 0.2
    radii = []
    for c in range(CHECKPOINTS):
        if c == 0:
            alpha = 0
            radius = straight_line_length * TRACK_RADIUS
            radii.append(radius)
            checkpoints.append((alpha, radius * math.cos(alpha), radius * math.sin(alpha)))

        elif c == CHECKPOINTS // 2:
            alpha = 2 * math.pi * c / CHECKPOINTS
            radius = min_radius_seg * TRACK_RADIUS
            radii.append(radius)
            checkpoints.append((alpha, radius * math.cos(alpha), radius * math.sin(alpha)))

        elif c == CHECKPOINTS - 1:
            alpha = 2 * math.pi * c / CHECKPOINTS
            start_alpha = 2 * math.pi * (-0.5) / CHECKPOINTS
            radius = straight_line_length * TRACK_RADIUS
            radii.append(radius)
            checkpoints.append((alpha, radius * math.cos(alpha), radius * math.sin(alpha)))

        else:
            alpha = 2 * math.pi * c / CHECKPOINTS + np.random.uniform(0, 2 * math.pi * 1 / CHECKPOINTS)
            radius = np.random.uniform(TRACK_RADIUS * min_radius_seg, TRACK_RADIUS * 1.0)
            radii.append(radius)
            checkpoints.append((alpha, radius * math.cos(alpha), radius * math.sin(alpha)))

            # make_straight = np.random.uniform(0, 1)
            # if make_straight < 0.4:
            #     checkpoints.append((alpha, radius * math.cos(alpha), radius * math.sin(alpha)))
            # elif 0.5 < make_straight < 0.75:
            #     checkpoints.append((alpha, radius * math.cos(alpha), checkpoints[-1][2]))
            # else:
            #     checkpoints.append((alpha, checkpoints[-1][1], radius * math.sin(alpha)))

    # import pdb
    # pdb.set_trace()
    # make a section as a rectangle corner
    # select a random point in the track and then make a rectangle corner
    # i_c = CHECKPOINTS // 2
    # checkpoints[i_c - 1] = checkpoints[i_c - 1][0], checkpoints[i_c - 1][1], checkpoints[i_c][2]
    # checkpoints[i_c] = checkpoints[i_c][0], checkpoints[i_c - 1][1], checkpoints[i_c][2]
    # checkpoints[i_c + 1] = checkpoints[i_c + 1][0], checkpoints[i_c][1], checkpoints[i_c + 1][2]

    # for i_c in range(idx_corner, idx_corner + ):
    #     # all the checkpoints should have the same x or y coordinate, the angle must be recalculated
    #     # get the checkpoint
    #     checkpoints[i_c - 1] = checkpoints[i_c - 1][0], checkpoints[i_c - 1][1], checkpoints[i_c][2]
    #     checkpoints[i_c] = checkpoints[i_c][0], checkpoints[i_c - 1][1], checkpoints[i_c][2]
    #     checkpoints[i_c + 1] = checkpoints[i_c + 1][0], checkpoints[i_c][1], checkpoints[i_c + 1][2]
    #
    #     # # get the previous and next checkpoint
    #     # prev_checkpoint = checkpoints[i_c - 1]
    #     # next_checkpoint = checkpoints[i_c + 1]
    #     #
    #     # # get the angle between the two checkpoints
    #     # angle = math.atan2(next_checkpoint[2] - prev_checkpoint[2], next_checkpoint[1] - prev_checkpoint[1])
    #     #
    #     # # get the distance between the two checkpoints
    #     # distance = np.linalg.norm(np.array(next_checkpoint[1:3]) - np.array(prev_checkpoint[1:3]))
    #     #
    #     # # get the new checkpoint
    #     # new_x = prev_checkpoint[1] + distance * 0.5 * math.cos(angle)
    #     # new_y = prev_checkpoint[2] + distance * 0.5 * math.sin(angle)
    #     #
    #     # # add the new checkpoint to the list
    #     # checkpoints.append((prev_checkpoint[0], new_x, new_y))

    # add last checkpoint to first
    # checkpoints.append((checkpoints[0][0], checkpoints[0][1], checkpoints[-1][2]))
    # last_alpha = checkpoints[-1][0]
    checkpoints.append((checkpoints[0][0], checkpoints[0][1], checkpoints[-1][2]))

    # Go from one checkpoint to another to create track
    x, y, beta = straight_line_length * TRACK_RADIUS, 0, 0
    dest_i = 0
    laps = 0
    track = []
    no_freeze = 10000
    visited_other_side = False
    while True:
        alpha = math.atan2(y, x)
        if visited_other_side and alpha > 0:
            laps += 1
            visited_other_side = False
        if alpha < 0:
            visited_other_side = True
            alpha += 2 * math.pi
        while True:
            failed = True
            while True:
                dest_alpha, dest_x, dest_y = checkpoints[dest_i % len(checkpoints)]
                if alpha <= dest_alpha:
                    failed = False
                    break
                dest_i += 1
                if dest_i % len(checkpoints) == 0:
                    break
            if not failed:
                break
            alpha -= 2 * math.pi
            continue
        r1x = math.cos(beta)
        r1y = math.sin(beta)
        p1x = -r1y
        p1y = r1x
        dest_dx = dest_x - x
        dest_dy = dest_y - y
        proj = r1x * dest_dx + r1y * dest_dy
        while beta - alpha > 1.5 * math.pi:
            beta -= 2 * math.pi
        while beta - alpha < -1.5 * math.pi:
            beta += 2 * math.pi
        prev_beta = beta

        if proj > threshold:
            beta -= max(TRACK_TURN_RATE, abs(threshold * proj))
        if proj < -threshold:
            beta += max(TRACK_TURN_RATE, abs(threshold * proj))
        x += p1x * TRACK_DETAIL_STEP
        y += p1y * TRACK_DETAIL_STEP
        track.append((alpha, prev_beta * 0.5 + beta * 0.5, x, y))
        if laps > 4:
            break
        no_freeze -= 1
        if no_freeze == 0:
            print("[info] track generation: no freez, stopping")
            break

    # Find closed loop
    i1, i2 = -1, -1
    i = len(track)
    while True:
        i -= 1
        if i == 0:
            return False, False, False

        pass_through_start = (track[i][0] > start_alpha and track[i - 1][0] <= start_alpha)
        if pass_through_start and i2 == -1:
            i2 = i
        elif pass_through_start and i1 == -1:
            i1 = i
            break

    print("[info] track generation: %i..%i -> %i-tiles track" % (i1, i2, i2 - i1))

    assert i1 != -1
    assert i2 != -1

    track = track[i1: i2 - 1]
    first_beta = track[0][1]
    first_perp_x = math.cos(first_beta)
    first_perp_y = math.sin(first_beta)

    # # Length of perpendicular jump to put together head and tail
    well_glued_together = np.sqrt(
        np.square(first_perp_x * (track[0][2] - track[-1][2]))
        + np.square(first_perp_y * (track[0][3] - track[-1][3]))
    )
    if well_glued_together > 1.5 * TRACK_DETAIL_STEP:
        return False, False, False

    # Converting to numpy array
    track_xy = [(x, y) for (a1, b1, x, y) in track]
    track_xy = np.array(track_xy)
    track_xy = np.concat((track_xy, track_xy[0][np.newaxis]))

    # randomly flip the track
    # if np.random.rand() < 0.5:
    #     track_xy = np.flip(track_xy, axis=0)
    # track_xy = np.flip(track_xy, axis=1)
    # track_xy = np.array(shp.LineString(track_xy).simplify(0.05).coords)

    # track_xy = np.array(shp.LineString(track_xy).simplify(0.05).coords)

    # get the normal vector to the track at each point
    track_normal = np.zeros_like(track_xy)
    for i in range(0, len(track_xy) - 1):
        dx = track_xy[i + 1, 0] - track_xy[i - 1, 0]
        dy = track_xy[i + 1, 1] - track_xy[i - 1, 1]
        track_normal[i] = [-dy, dx]

    # normalize the normal vector
    track_norm = np.linalg.norm(track_normal, axis=1)[:, None]
    track_normal /= track_norm

    # create varying width

    if max_width == min_width:
        varying_width = np.ones(len(checkpoints)) * max_width
    else:
        varying_width = np.random.random(len(checkpoints)) * (max_width - min_width) + min_width
        # make sure that max and min width are included
        varying_width[0] = max_width
        varying_width[-1] = max_width
        varying_width[len(varying_width) // 2] = min_width

        # make varying width smoother by using a sin function
        # x_vals = np.linspace(0, 4 * np.pi, len(checkpoints))
        # varying_width = (np.sin(x_vals + np.random.uniform(0, 2 * np.pi)) + 1) / 2 * (max_width - min_width) + min_width

    # add shifted by one
    varying_width = [[x, y] for x, y in zip(varying_width[:-1], varying_width[1:])]
    varying_width = np.concatenate(varying_width)
    varying_width = np.append(varying_width, varying_width[0])

    range_width = np.linspace(0, len(track_xy), len(varying_width))
    varying_width = np.interp(np.arange(len(track_xy)), range_width, varying_width)

    # get the inner and outer track boundaries

    track_xy_offset_in = track_xy + (varying_width[:, None] / 2) * track_normal
    track_xy_offset_out = track_xy - (varying_width[:, None] / 2) * track_normal
    track_xy_offset_in_np = np.array(track_xy_offset_in)
    track_xy_offset_out_np = np.array(track_xy_offset_out)

    # append the first point to the end of the array
    # track_xy_offset_in_np = np.append(track_xy_offset_in_np, [track_xy_offset_in_np[0]], axis=0)
    # track_xy_offset_out_np = np.append(track_xy_offset_out_np, [track_xy_offset_out_np[0]], axis=0)

    # close offsets
    # IMPORTANT: buffer add 2 times +1 to the width
    track_xy_offset_in_np = np.array(shp.Polygon(track_xy_offset_in_np).buffer(0).exterior.xy).T
    track_xy_offset_out_np = np.array(shp.Polygon(track_xy_offset_out_np).buffer(0).exterior.xy).T

    # smooth the track boundaries by a simple moving average
    # for i in range(2):
    #     track_xy_offset_in_np = np.convolve(track_xy_offset_in_np[:, 0], np.ones(3) / 3, mode="same")
    #     track_xy_offset_out_np = np.convolve(track_xy_offset_out_np[:, 0], np.ones(3) / 3, mode="same")

    # track_xy_offset_in_np = np.array(shp.LineString(track_xy_offset_in_np).simplify(.25).coords)
    # track_xy_offset_out_np = np.array(shp.LineString(track_xy_offset_out_np).simplify(.25).coords)

    track_xyw = np.append(track_xy, varying_width[:, None], axis=1)

    # carry out a sanity check by calculating the distance from the centerline to the inner and outer track for each point and compare it to the width
    for i in range(len(track_xy)):

        dist_in = np.min(np.linalg.norm(track_xy_offset_in_np - track_xyw[i, :2], axis=1))
        dist_out = np.min(np.linalg.norm(track_xy_offset_out_np - track_xyw[i, :2], axis=1))

        if 0.95 * track_xyw[i, 2] / 2 > dist_in or 0.95 * track_xyw[i, 2] / 2 > dist_out or dist_in > 2.5 * track_xyw[
            i, 2] / 2 or dist_out > 2.5 * track_xyw[i, 2] / 2:
            # import pdb;
            # pdb.set_trace()
            print("Sanity check failed")
            return False, False, False

    return track_xyw[:-1], track_xy_offset_in_np, track_xy_offset_out_np


def convert_track(track, track_int, track_ext, track_id, out_dir):
    # converts track to image and saves the centerline as waypoints
    fig, ax = plt.subplots(dpi=100, facecolor="lightgray")
    ax.set_facecolor("lightgray")
    fig.set_size_inches(20, 20)

    # fill area between the inner and outer track: track_int and track_ext with white.
    ax.fill(track_ext[:, 0], track_ext[:, 1], color="white", alpha=1.0)
    ax.fill(track_int[:, 0], track_int[:, 1], color="lightgray", alpha=1.0)
    ax.plot(track_int[:, 0], track_int[:, 1], color="black", linewidth=3, alpha=1.0)
    ax.plot(track_ext[:, 0], track_ext[:, 1], color="black", linewidth=3, alpha=1.0)

    # plot the centerline
    plt.tight_layout()
    ax.set_aspect("equal")
    # ax.set_xlim(-30, 30)
    # ax.set_ylim(-30, 30)
    plt.axis("off")
    # resolution (float): resolution of the map in meters/cell
    # resolution = 0.05  # 20 cells per meter, map has 2000x2000 cells, so 100x100 meters

    # add the origin as a red dot
    # ax.scatter(track[0, 0], track[0, 1], color="red", s=20)

    # add a subfolder to the out directory
    out_dir = out_dir / f"{track_id}"

    # if the folder exists, delete it first to make sure there are no old files
    if out_dir.exists():
        for file in out_dir.iterdir():
            # print("deleting file: ", file)
            file.unlink()
    else:
        # create the folder
        out_dir.mkdir(parents=True, exist_ok=False)

    track_filepath = out_dir / f"{track_id}.png"
    fig.savefig(track_filepath, dpi=100)  # 80) # uses the same dpi as the fig

    # with centerline, close the loop
    track_2 = np.append(track, [track[0]], axis=0)
    ax.plot(track_2[:, 0], track_2[:, 1], color="red", linewidth=2, alpha=1.0)

    # highlight the first point
    ax.scatter(track_2[0, 0], track_2[0, 1], color="green", s=40)
    ax.scatter(track_2[10, 0], track_2[10, 1], color="blue", s=40)

    track_filepath_with_centerline = out_dir / f"{track_id}_with_centerline.png"
    fig.savefig(track_filepath_with_centerline, dpi=100)  # 80) # uses the same dpi as the fig

    plt.close()

    # map_width, map_height = fig.canvas.get_width_height()
    # print("[info] map image size: ", map_width, map_height)
    # get the resolution of the axis
    # ax.get_xaxis().get_major_ticks()[0].label1.get_text()

    # Transform the track center line into pixel coordinates
    width_m = track[:, 2]
    track_pixels = ax.transData.transform(track[:, :2])
    track_int_pixels = ax.transData.transform(track_int[:, :2])
    track_ext_pixels = ax.transData.transform(track_ext[:, :2])

    origin_x_pix = track_pixels[0, 0]
    origin_y_pix = track_pixels[0, 1]

    # import pdb
    # pdb.set_trace()

    resolution = np.linalg.norm(track[0, :2] - track[1, :2]) / np.linalg.norm(track_pixels[0] - track_pixels[1])

    print("[info] resolution: ", resolution)

    print(f'[info] origin_x_pix: {origin_x_pix}, origin_y_pix: {origin_y_pix}')

    track_pixels_centered = track_pixels - np.array([[origin_x_pix, origin_y_pix]])

    map_origin_x = -origin_x_pix * resolution
    map_origin_y = -origin_y_pix * resolution

    # TODO: Check this part here!
    # distance between two points in meters
    # distance = np.mean(np.sqrt(np.sum(np.diff(xy_pixels, axis=0) ** 2, axis=1)))
    # distance = distance * resolution

    # distance between the out and inner track
    # distance = np.linalg.norm(track_int[0] - track_ext[0]) * resolution

    distances = np.linalg.norm(track_int_pixels[0] - track_ext_pixels[0]) * resolution

    print("[info] Distance between walls in meters: ", distances)

    # Convert image using cv2
    cv_img = cv2.imread(str(track_filepath), -1)
    cv_img_bw = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    # Save image
    cv2.imwrite(str(track_filepath), cv_img_bw)
    cv2.imwrite(str(track_filepath.with_suffix(".pgm")), cv_img_bw)

    # with centerline image
    cv_img_with_centerline = cv2.imread(str(track_filepath_with_centerline), -1)
    # cv_img_bw = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    # Save image
    # cv2.imwrite(str(track_filepath_with_centerline), cv_img_with_centerline)

    # create yaml file
    with open(track_filepath.with_suffix(".yaml"), "w") as yaml:
        yaml.write(f"image: map{track_id}.pgm\n")
        yaml.write(f"resolution: {resolution}\n")
        yaml.write(f"origin: [{map_origin_x},{map_origin_y},0.000000]\n")
        yaml.write("negate: 0\n")
        yaml.write("occupied_thresh: 0.45\n")
        yaml.write("free_thresh: 0.196")

    # Saving centerline as a csv
    centerline_filepath = out_dir / f"{track_id}_centerline.csv"
    with open(centerline_filepath, "w") as waypoints_csv:
        waypoints_csv.write("#x,y,w\n")
        for row, width in zip(track_pixels_centered, [distances] * len(track_pixels_centered)):
            waypoints_csv.write(f"{resolution * row[0]}, {resolution * row[1]}, {width / 2}, {width / 2}\n")
    return cv_img_with_centerline


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed", type=int, default=42, help="The seed for the numpy rng"
    )
    parser.add_argument(
        "--n_maps", type=int, default=1, help="Number of maps to create"
    )
    parser.add_argument(
        "--out_dir", type=pathlib.Path, default="./maps", help="Out directory"
    )
    args = parser.parse_args()
    np.random.seed(args.seed)

    if args.n_maps > len(cities):
        print(f"[warning] number of maps {args.n_maps} is larger than the number of available city names {len(cities)}")
        args.n_maps = len(cities)
        print(f"[info] setting number of maps to {args.n_maps}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    i = 0
    all_tracks = []

    import matplotlib

    matplotlib.use('TkAgg')

    while i < args.n_maps:
        track_id = cities[i]
        print(f"[info] creating track {i}: {track_id}")

        # np.clip(np.random.normal(loc=20, scale=2.5), 15, 25).astype(int)
        # CHECKPOINTS = np.random.randint(CHECKPOINTS - 2, CHECKPOINTS + 2)
        # TRACK_RADIUS = np.random.randint(TRACK_RADIUS - 1, TRACK_RADIUS + 1)

        avg_width = np.random.uniform(1.5, 1.8)
        min_width = avg_width * 0.8  # np.clip(np.random.normal(loc=avg_width - 0.2, scale=0.1), 1.4, avg_width - 0.05)
        max_width = avg_width * 1.2  # np.clip(np.random.normal(loc=avg_width + 0.2, scale=0.1), avg_width + 0.05, 2.2)

        try:
            track, track_int, track_ext = create_track(
                CHECKPOINTS=14,
                TRACK_RADIUS=6 + np.random.uniform(-1.0, 1.0),
                TRACK_DETAIL_STEP=0.35,  # higher makes smoother track
                TRACK_TURN_RATE=np.deg2rad(15),  # min_angle_change per step
                threshold=0.075,  # lower creates smoother turns
                min_width=min_width,
                max_width=max_width
            )



        except Exception as e:
            print(f"[info] track generation failed: {e}")
            continue

        if track is False:
            print("[info] track generation failed")
            continue
        cv_img_bw = convert_track(track, track_int, track_ext, track_id=track_id, out_dir=out_dir)

        # show the track cv_img_bw to the user using matplotlib. the user should be able to say if the track is good or not (press y or n) and based on that keep or discard the track
        plt.figure(dpi=200)
        plt.imshow(cv_img_bw, cmap="gray")

        # show image but continue the code execution to the user input and open window in background
        plt.axis("off")
        plt.tight_layout()
        plt.show(block=False)

        user_input = input("Is this track good? (y/n): ")

        plt.close()

        if user_input.lower() != "y":
            print("[info] discarding track")
            continue

        all_tracks.append(cv_img_bw)
        print(f"[info] saved track {track_id} in {out_dir}/")
        i += 1

    # n_rows = np.sqrt(args.n_maps).astype(int)
    # n_cols = np.ceil(args.n_maps / n_rows).astype(int)
    n_cols = 5
    n_rows = np.ceil(args.n_maps / n_cols).astype(int)

    fig, ax = plt.subplots(n_rows, n_cols, dpi=300, figsize=(n_cols * 3, n_rows * 3))
    ax = ax.flatten()
    for i, track in enumerate(all_tracks):
        ax[i].imshow(track)  # , cmap="gray")
        # add the name of the track as title
        track_name = cities[i]
        # Capitalize the first letter of each word in the track name and replace underscores with spaces
        track_name = track_name.replace("_", " ").title()
        ax[i].set_title(track_name)
        ax[i].axis("off")
    # turn off the empty plots
    if len(all_tracks) < len(ax):
        for i in range(len(all_tracks), len(ax)):
            ax[i].axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / "overview.pdf")
    plt.close()
    print(f"[info] saved overview in {out_dir}/")
