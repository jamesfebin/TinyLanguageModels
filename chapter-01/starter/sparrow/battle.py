"""The before/after battle video: the Sparrow fires at enemies it never trained on.

Everything here reads a run's history.json, so it needs no model and no GPU.
Ship sprites are CC0, from Foozle's Void packs (see sprites/LICENSE.txt).
Text is Space Mono, under the SIL Open Font License (see fonts/OFL.txt).
"""

import json
import math
import random
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

CELLS = 31  # cells on the Ring (the same numbers as your Ring code)
FLIGHT_TICKS = 3

ENEMIES = 20  # train.py records where it aims at the same 20 combat enemies every eval
SHOWN = 5  # how many of them the video plays

W, H, FPS = 1280, 720, 30
SPACE = (11, 16, 32)
STAR = (70, 80, 110)
CELL = (52, 62, 96)
TEXT = (216, 222, 239)
MUTED = (140, 150, 180)
HIT = (95, 227, 155)
MISS = (255, 107, 107)
RETICLE = (255, 180, 84)
RADIUS, CENTER_Y = 235, 400
INTRO, TICK, PAUSE = 14, 16, 40  # frames: turn and aim, one tick of flight, after the shot

SPRITES = Path(__file__).parent / "sprites"
FONTS = Path(__file__).parent / "fonts"  # Space Mono (OFL), the font of the book's diagrams


def save_history(run_dir, history, drills):
    """Store the training log plus the battle enemies, so the video needs no model."""
    situations = drills.combat_inputs[:ENEMIES, :2] % CELLS  # ids back to (position, speed): speed ids start at 31
    battle = dict(situations=situations.tolist(),
                  targets=drills.combat_targets[:ENEMIES].tolist())
    (Path(run_dir) / "history.json").write_text(json.dumps(dict(history=history, battle=battle)))


def save_pictures(run_dir):
    print("saved", save_before_after(run_dir))


def load(run_dir):
    run = json.loads((Path(run_dir) / "history.json").read_text())
    run["name"] = Path(run_dir).name
    run["summary"] = summarize(run["history"])
    return run


def summarize(history):
    def first(key, level):
        return next((row["step"] for row in history if row[key] >= level), None)

    return dict(memorized_step=first("drill_hits", 0.99), grokked_step=first("combat_hits", 0.99),
                final_step=history[-1]["step"], final_combat_hits=history[-1]["combat_hits"])


def signed_speed(speed):
    """Speed 30 on a 31-cell ring is the same as 1 cell backwards; draw it that way."""
    return speed if speed <= CELLS // 2 else speed - CELLS


# ---------------------------------------------------------------- sprites


def frames_of(name, size, scale=2):
    sheet = Image.open(SPRITES / name).convert("RGBA")
    return [sheet.crop((i * size, 0, (i + 1) * size, size)).resize((size * scale, size * scale), Image.NEAREST)
            for i in range(sheet.width // size)]


class Sprites:
    def __init__(self):
        self.sparrow = frames_of("sparrow.png", 48)[0]
        self.shell = frames_of("shell.png", 32)
        self.enemy = frames_of("enemy.png", 64)[0]
        self.engine = frames_of("enemy-engine.png", 64)
        self.explosion = frames_of("enemy-explosion.png", 64)


def paste(frame, sprite, x, y, degrees=0.0):
    if degrees:
        sprite = sprite.rotate(degrees, resample=Image.NEAREST, expand=True)
    frame.alpha_composite(sprite, (int(x - sprite.width / 2), int(y - sprite.height / 2)))


def cell_xy(cx, cell, radius=RADIUS):
    """Cell 0 is at the top; cells run clockwise."""
    angle = 2 * math.pi * cell / CELLS
    return cx + radius * math.sin(angle), CENTER_Y - radius * math.cos(angle)


# ---------------------------------------------------------------- one side of the video


def draw_side(frame, sprites, fonts, cx, title, subtitle, aim, position, speed, target, t, hits, fired):
    """One Sparrow firing at one enemy. t counts ticks since the shot (negative while aiming)."""
    draw = ImageDraw.Draw(frame)
    for cell in range(CELLS):
        x, y = cell_xy(cx, cell)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=CELL)
    draw.text((cx, 40), title, font=fonts[0], fill=TEXT, anchor="mm")
    draw.text((cx, 72), subtitle, font=fonts[1], fill=MUTED, anchor="mm")
    draw.text((cx, 690), f"hits {hits}/{fired}", font=fonts[0], fill=TEXT, anchor="mm")

    hit = aim == target
    landed = t >= FLIGHT_TICKS
    aiming = t > -INTRO / TICK / 2
    turn = -360 * aim / CELLS

    # the reticle on the cell the computer picked: orange, then green or red
    if aiming:
        rx, ry = cell_xy(cx, aim)
        color = (HIT if hit else MISS) if landed else RETICLE
        draw.ellipse((rx - 16, ry - 16, rx + 16, ry + 16), outline=color, width=3)
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            draw.line((rx + dx * 10, ry + dy * 10, rx + dx * 22, ry + dy * 22), fill=color, width=3)

    # the enemy circles the Sparrow, `speed` cells every tick, whatever we do
    cell = position + signed_speed(speed) * t
    if not (landed and hit):
        for back in range(1, 13):  # a fading trail, so you can see it circling
            tx, ty = cell_xy(cx, cell - signed_speed(speed) * back / 8)
            r = 3 - back / 6
            shade = tuple(int(c * (1 - back / 14) + b * back / 14) for c, b in zip(RETICLE, SPACE))
            draw.ellipse((tx - r, ty - r, tx + r, ty + r), fill=shade)
        ex, ey = cell_xy(cx, cell)
        heading = 360 * cell / CELLS + (90 if signed_speed(speed) > 0 else -90)  # clockwise from up
        ship = sprites.enemy.copy()
        ship.alpha_composite(sprites.engine[int(t * 8) % len(sprites.engine)])
        paste(frame, ship, ex, ey, -heading)  # sprites point up; PIL rotates counter-clockwise

    # the Sparrow turns to the reticle and fires at t = 0; the shell takes FLIGHT_TICKS
    paste(frame, sprites.sparrow, cx, CENTER_Y, turn if aiming else 0)
    if 0 <= t < FLIGHT_TICKS:
        sx, sy = cell_xy(cx, aim, RADIUS * t / FLIGHT_TICKS)
        paste(frame, sprites.shell[int(t * 6) % len(sprites.shell)], sx, sy, turn)
    if landed:
        k = int((t - FLIGHT_TICKS) * TICK / 2)
        bx, by = cell_xy(cx, aim)
        if hit and k < len(sprites.explosion):
            paste(frame, sprites.explosion[k], bx, by)
        elif not hit and k < 10:
            draw.ellipse((bx - 6 - 2 * k, by - 6 - 2 * k, bx + 6 + 2 * k, by + 6 + 2 * k), outline=MISS, width=2)


def save_before_after(run_dir, before=None, after=None):
    """Two moments of training side by side, firing at the same combat enemies.

    The default is the first eval where drills are memorized, and the last eval.
    """
    run = load(run_dir)
    rows = run["history"]
    if before is None:
        before = next((i for i, r in enumerate(rows) if r["drill_hits"] >= 0.99), 0)
    if after is None:
        after = len(rows) - 1
    situations, targets = run["battle"]["situations"], run["battle"]["targets"]
    # moving, but slow enough to follow by eye
    enemies = [e for e, (_, speed) in enumerate(situations) if 1 <= abs(signed_speed(speed)) <= 4][:SHOWN]

    sprites = Sprites()
    fonts = (ImageFont.truetype(str(FONTS / "SpaceMono-Bold.ttf"), 22),
             ImageFont.truetype(str(FONTS / "SpaceMono-Regular.ttf"), 16))
    random.seed(3)
    stars = [(random.randrange(W), random.randrange(H), random.choice([1, 1, 1, 2])) for _ in range(160)]
    sides = [(W // 4, "EARLY", "aces every practice drill", rows[before]),
             (3 * W // 4, "LATER", "same drills, more practice", rows[after])]

    path = Path(run_dir) / "before_after.mp4"
    ffmpeg = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "20", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    hits = [0, 0]
    for n, enemy in enumerate(enemies):
        position, speed = situations[enemy]
        target = targets[enemy]
        for f in range(INTRO + FLIGHT_TICKS * TICK + PAUSE):
            t = (f - INTRO) / TICK
            landed = t >= FLIGHT_TICKS
            frame = Image.new("RGBA", (W, H), SPACE + (255,))
            draw = ImageDraw.Draw(frame)
            for x, y, s in stars:
                draw.rectangle((x, y, x + s - 1, y + s - 1), fill=STAR)
            draw.line((W // 2, 20, W // 2, H - 20), fill=(30, 38, 64), width=2)
            for k, (cx, title, subtitle, row) in enumerate(sides):
                aim = row["battle_aims"][enemy]
                draw_side(frame, sprites, fonts, cx, title, subtitle, aim, position, speed, target, t,
                          hits[k] + (landed and aim == target), n + landed)
            ffmpeg.stdin.write(frame.convert("RGB").tobytes())
        for k, (_, _, _, row) in enumerate(sides):
            hits[k] += row["battle_aims"][enemy] == target
    ffmpeg.stdin.close()
    ffmpeg.wait()
    return path
