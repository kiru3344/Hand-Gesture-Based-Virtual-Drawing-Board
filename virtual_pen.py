import cv2
import numpy as np
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0)
canvas = None
prev_x, prev_y = 0, 0


eraser_button_pos = (10, 10, 60, 60)
color_panel_button_pos = (70, 10, 120, 60)
clear_button_pos = (130, 10, 180, 60)
thickness_button_pos = (190, 10, 270, 60)
shape_button_pos = (280, 10, 350, 60)

thickness_options = {
    "Thin": ((200, 70, 250, 100), 3),
    "Medium": ((260, 70, 310, 100), 7),
    "Thick": ((320, 70, 370, 100), 12)
}

color_buttons = {
    "Red":     ((380, 10, 430, 60), (0, 0, 255)),
    "Green":   ((440, 10, 490, 60), (0, 255, 0)),
    "Blue":    ((500, 10, 550, 60), (255, 0, 0)),
    "Yellow":  ((560, 10, 610, 60), (0, 255, 255)),
    "Black":   ((620, 10, 670, 60), (0, 0, 0)),
    "White":   ((680, 10, 730, 60), (255, 255, 255))
}

shape_buttons = {
    "Line":     ((290, 70, 340, 100), 'line'),
    "Circle":   ((350, 70, 410, 100), 'circle'),
    "Rect":     ((420, 70, 480, 100), 'rectangle'),
    "Ellipse":  ((490, 70, 550, 100), 'ellipse'),
    "Triangle": ((560, 70, 620, 100), 'triangle')
}


eraser_mode = False
color_panel_visible = False
thickness_panel_visible = False
shape_panel_visible = False
pen_color = (0, 0, 255)
thickness = 5
strokes = []
clear_pressed = False
current_shape = None

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        if canvas is None:
            canvas = np.zeros_like(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

      
        def draw_button(pos, label, active=False, color=(0, 255, 255)):
            x1, y1, x2, y2 = pos
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0) if active else color, -1)
            cv2.putText(frame, label, (x1 + 5, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

        draw_button(eraser_button_pos, "Eraser", eraser_mode)
        draw_button(color_panel_button_pos, "Color", color_panel_visible)
        draw_button(clear_button_pos, "Clear", False, (200, 200, 200))
        draw_button(thickness_button_pos, "Thickness", thickness_panel_visible, (100, 100, 100))
        draw_button(shape_button_pos, "Shape", shape_panel_visible, (180, 180, 255))

        if color_panel_visible and not eraser_mode:
            for name, ((x1, y1, x2, y2), color) in color_buttons.items():
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
                text_color = (0, 0, 0) if sum(color) > 400 else (255, 255, 255)
                cv2.putText(frame, name, (x1 + 5, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)

        if thickness_panel_visible:
            for label, ((x1, y1, x2, y2), _) in thickness_options.items():
                cv2.rectangle(frame, (x1, y1), (x2, y2), (150, 150, 150), -1)
                cv2.putText(frame, label, (x1 + 5, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        if shape_panel_visible:
            for label, ((x1, y1, x2, y2), _) in shape_buttons.items():
                cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), -1)
                cv2.putText(frame, label, (x1 + 2, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                index = hand_landmarks.landmark[8]
                middle = hand_landmarks.landmark[12]
                x, y = int(index.x * w), int(index.y * h)
                mx, my = int(middle.x * w), int(middle.y * h)

              
                if eraser_button_pos[0] <= x <= eraser_button_pos[2] and eraser_button_pos[1] <= y <= eraser_button_pos[3]:
                    eraser_mode = True
                    color_panel_visible = False
                    thickness_panel_visible = False
                    shape_panel_visible = False

                elif color_panel_button_pos[0] <= x <= color_panel_button_pos[2] and color_panel_button_pos[1] <= y <= color_panel_button_pos[3]:
                    color_panel_visible = not color_panel_visible
                    if color_panel_visible:
                        eraser_mode = False
                        thickness_panel_visible = False
                        shape_panel_visible = False

                elif clear_button_pos[0] <= x <= clear_button_pos[2] and clear_button_pos[1] <= y <= clear_button_pos[3]:
                    if not clear_pressed:
                        canvas = np.zeros_like(frame)
                        strokes.clear()
                        clear_pressed = True
                else:
                    clear_pressed = False

                if thickness_button_pos[0] <= x <= thickness_button_pos[2] and thickness_button_pos[1] <= y <= thickness_button_pos[3]:
                    thickness_panel_visible = not thickness_panel_visible
                    if thickness_panel_visible:
                        color_panel_visible = False
                        eraser_mode = False
                        shape_panel_visible = False

                if shape_button_pos[0] <= x <= shape_button_pos[2] and shape_button_pos[1] <= y <= shape_button_pos[3]:
                    shape_panel_visible = not shape_panel_visible
                    if shape_panel_visible:
                        eraser_mode = False
                        thickness_panel_visible = False
                        color_panel_visible = False

                if thickness_panel_visible:
                    for label, ((x1, y1, x2, y2), thick) in thickness_options.items():
                        if x1 <= x <= x2 and y1 <= y <= y2:
                            thickness = thick

                if color_panel_visible and not eraser_mode:
                    for name, ((x1, y1, x2, y2), color) in color_buttons.items():
                        if x1 <= x <= x2 and y1 <= y <= y2:
                            pen_color = color

                if shape_panel_visible:
                    for label, ((x1, y1, x2, y2), shape) in shape_buttons.items():
                        if x1 <= x <= x2 and y1 <= y <= y2:
                            current_shape = shape

                if abs(y - my) > 40:
                    draw_color = (0, 0, 0) if eraser_mode else pen_color
                    draw_thickness = 30 if eraser_mode else thickness

                    if current_shape:
                        if prev_x == 0 and prev_y == 0:
                            prev_x, prev_y = x, y
                        else:
                            start, end = (prev_x, prev_y), (x, y)
                            if current_shape == 'line':
                                strokes.append((start, end, draw_color, draw_thickness, 'line'))
                                cv2.line(canvas, start, end, draw_color, draw_thickness)
                            elif current_shape == 'circle':
                                radius = int(np.hypot(x - prev_x, y - prev_y))
                                strokes.append((start, radius, draw_color, draw_thickness, 'circle'))
                                cv2.circle(canvas, start, radius, draw_color, draw_thickness)
                            elif current_shape == 'rectangle':
                                strokes.append((start, end, draw_color, draw_thickness, 'rectangle'))
                                cv2.rectangle(canvas, start, end, draw_color, draw_thickness)
                            elif current_shape == 'ellipse':
                                center = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
                                axes = (abs(end[0] - start[0]) // 2, abs(end[1] - start[1]) // 2)
                                strokes.append((center, axes, draw_color, draw_thickness, 'ellipse'))
                                cv2.ellipse(canvas, center, axes, 0, 0, 360, draw_color, draw_thickness)
                            elif current_shape == 'triangle':
                                pt3 = (2 * start[0] - end[0], end[1])
                                triangle = np.array([start, end, pt3])
                                strokes.append((triangle, draw_color, draw_thickness, 'triangle'))
                                cv2.drawContours(canvas, [triangle], 0, draw_color, draw_thickness)
                            prev_x, prev_y = 0, 0
                            current_shape = None
                    else:
                        if prev_x == 0 and prev_y == 0:
                            prev_x, prev_y = x, y
                        strokes.append(((prev_x, prev_y), (x, y), draw_color, draw_thickness, 'line'))
                        cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, draw_thickness)
                        prev_x, prev_y = x, y
                else:
                    prev_x, prev_y = 0, 0

                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        merged = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)
        cv2.imshow("Virtual Drawing Board", merged)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite("drawing_saved.png", canvas)
        elif key == ord('u') and strokes:
            canvas = np.zeros_like(frame)
            strokes.pop()
            for item in strokes:
                shape = item[-1]
                if shape == 'line':
                    p1, p2, col, thick, _ = item
                    cv2.line(canvas, p1, p2, col, thick)
                elif shape == 'circle':
                    center, radius, col, thick, _ = item
                    cv2.circle(canvas, center, radius, col, thick)
                elif shape == 'rectangle':
                    p1, p2, col, thick, _ = item
                    cv2.rectangle(canvas, p1, p2, col, thick)
                elif shape == 'ellipse':
                    center, axes, col, thick, _ = item
                    cv2.ellipse(canvas, center, axes, 0, 0, 360, col, thick)
                elif shape == 'triangle':
                    triangle_cnt, col, thick, _ = item
                    cv2.drawContours(canvas, [triangle_cnt], 0, col, thick)
        elif key == 27:
            canvas = np.zeros_like(frame)
            strokes.clear()

cap.release()
cv2.destroyAllWindows()