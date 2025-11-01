import numpy as np
import torch, os, json, base64, cv2, boto3
from ultralytics import YOLO
import gc
import os
import copy

IOU_THRESHOLD = 0.5

def calculate_iou(box1, box2):
    # box = [x1, y1, x2, y2]
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    print("intersection_area", intersection_area)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - intersection_area
    print("union_area", union_area)

    if union_area == 0:
        return 0.0

    return intersection_area / union_area

def update_coordinates(boxes_list):
    import os
    new_boxes_list = copy.deepcopy(boxes_list)
    for boxes in new_boxes_list:
        # Используем os.path.basename для кроссплатформенной работы
        basename = os.path.basename(boxes['source_image_path'])
        splitted = basename.split('_')
        x_min = int(splitted[-2].split('.')[0])
        y_min = int(splitted[-1].split('.')[0])

        for box in boxes['coordinates']:
            box[0] = box[0] + x_min
            box[1] = box[1] + y_min
            box[2] = box[2] + x_min
            box[3] = box[3] + y_min

    return new_boxes_list
    
def verbose(all_boxes, i, j, iou):
    print(f"Боксы с IoU > {IOU_THRESHOLD}:")
    print(f"Бокс 1: {all_boxes[i]['coordinates']} (из {all_boxes[i]['source']})")
    print(f"Бокс 2: {all_boxes[j]['coordinates']} (из {all_boxes[j]['source']})")         
    print(f"IoU: {iou:.4f}")    
    print("---")

def filter_iou(boxes_list):
    new_boxes_list = update_coordinates(boxes_list)
    all_boxes = []
    for box_group in new_boxes_list:
        source_path = box_group['source_image_path']
        for coord in box_group['coordinates']:
            all_boxes.append({
                'coordinates': coord,
                'source': source_path
            })

    with_duplicates = len(all_boxes)
    print(f"Всего боксов для сравнения: {with_duplicates}")
    count = 0
    duplicates_list = []
    for i in range(len(all_boxes)):
        for j in range(i + 1, len(all_boxes)):
            iou = calculate_iou(all_boxes[i]['coordinates'], all_boxes[j]['coordinates'])
            if iou > IOU_THRESHOLD:
                if all_boxes[i]['coordinates'] not in duplicates_list:
                    duplicates_list.append(all_boxes[i]['coordinates'])
                    verbose(all_boxes, i, j, iou)
                    count += 1
                else:
                    if all_boxes[j]['coordinates'] not in duplicates_list:
                        duplicates_list.append(all_boxes[j]['coordinates'])
                        verbose(all_boxes, i, j, iou)
                        count += 1
    filtered_boxes_list = []       
    
    for boxes in new_boxes_list:
        coordinates = []
        for box in boxes['coordinates']:
            if box not in duplicates_list:
                coordinates.append(box)
        if coordinates:
            filtered_boxes_list.append({
                'source_image_path': boxes['source_image_path'],
                'coordinates': coordinates
            })


    print(f"Количество боксов с IoU > {IOU_THRESHOLD}: {count}")
    without_duplicates = len(all_boxes) - count
    print(f"Количество боксов без дубликатов: {without_duplicates}")
    return filtered_boxes_list  

    
def model_fn(model_dir):
    print("Executing model_fn from inference.py ...")
    env = os.environ
    model = YOLO(os.path.join(model_dir, env['YOLO11_MODEL']))
    return model

def input_fn(request_body, request_content_type):
    print("Executing input_fn from inference.py ...")
    
    if request_content_type == 'application/json':
        data = json.loads(request_body)
        
        # Check if it's bucket and prefix
        if 'bucket' in data and 'prefix' in data:
            bucket = data['bucket']
            prefix = data['prefix']
            print(f"Processing S3 folder - Bucket: {bucket}, Prefix: {prefix}")
            
            # Download images from S3
            s3_client = boto3.client('s3')
            
            try:
                response = s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix)
                print(f"S3 list_objects_v2 response: {response.get('KeyCount', 0)} objects found")
            except Exception as e:
                print(f"Error listing S3 objects: {e}")
                raise
            
            images = []
            image_paths = []
            
            if 'Contents' in response:
                print(f"Found {len(response['Contents'])} objects in S3")
                for obj in response['Contents']:
                    key = obj['Key']
                    print(f"Checking object: {key}")
                    
                    # Filter only image files
                    if key.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        try:
                            print(f"Downloading image: {key}")
                            file_obj = s3_client.get_object(Bucket=bucket, Key=key)
                            file_content = file_obj['Body'].read()
                            print(f"Downloaded {len(file_content)} bytes")
                            
                            # Decode image
                            jpg_as_np = np.frombuffer(file_content, dtype=np.uint8)
                            img = cv2.imdecode(jpg_as_np, flags=-1)
                            
                            if img is not None:
                                print(f"Successfully decoded image: {key}, shape: {img.shape}")
                                images.append(img)
                                # Store full S3 path
                                image_paths.append(f"s3://{bucket}/{key}")
                            else:
                                print(f"Failed to decode image: {key}")
                        except Exception as e:
                            print(f"Error processing image {key}: {e}")
                            continue
                    else:
                        print(f"Skipping non-image file: {key}")
            else:
                print(f"No 'Contents' in S3 response for prefix: {prefix}")
            
            print(f"Total images loaded: {len(images)}")
            
            # Check if we have any images
            if len(images) == 0:
                raise ValueError(f"No valid images found in s3://{bucket}/{prefix}")
            
            return {'images': images, 'paths': image_paths}
        
        # Single base64 image (backward compatible)
        elif 'image' in data:
            jpg_original = base64.b64decode(data['image'])
            jpg_as_np = np.frombuffer(jpg_original, dtype=np.uint8)
            img = cv2.imdecode(jpg_as_np, flags=-1)
            image_name = data.get('image_name', 'single_image.png')
            return {'images': [img], 'paths': [image_name]}
    
    # Legacy: direct base64 content
    else:
        jpg_original = base64.b64decode(request_body)
        jpg_as_np = np.frombuffer(jpg_original, dtype=np.uint8)
        img = cv2.imdecode(jpg_as_np, flags=-1)
        return {'images': [img], 'paths': ['single_image.png']}
    
def predict_fn(input_data, model):
    print("Executing predict_fn from inference.py ...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")
    model.to(device)
    
    images = input_data['images']
    paths = input_data['paths']
    print(f"Number of images to process: {len(images)}")
    
    if len(images) == 0:
        raise ValueError("No images to process in predict_fn")
    
    # Process images in smaller batches to avoid OOM
    batch_size = 50  # Adjust based on your GPU memory and image sizes
    all_results = []
    
    for i in range(0, len(images), batch_size):
        batch_images = images[i:i + batch_size]
        batch_paths = paths[i:i + batch_size]
        
        print(f"Processing batch {i//batch_size + 1}/{(len(images) + batch_size - 1)//batch_size}")
        
        with torch.no_grad():
            batch_results = model(batch_images)
            
            # Extract only necessary information immediately
            for result, image_path, image in zip(batch_results, batch_paths, batch_images):                
                coordinates = []
                
                if result.boxes is not None:
                    boxes = result.boxes.cpu().numpy()
                    
                    # Extract xyxy format (left, top, right, bottom)
                    for box in boxes.xyxy:
                        left, top, right, bottom = box.tolist()
                        coordinates.append([left, top, right, bottom])
                
                # Only store results if there are detections
                if coordinates:
                    all_results.append({
                        'source_image_path': image_path,
                        'coordinates': coordinates,
                    })
            
            # Clear GPU cache after each batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Force garbage collection
            del batch_results
            gc.collect()
    filtered_boxes_list = filter_iou(all_results)
    print(f"filtered_boxes_list: {filtered_boxes_list}")
    return filtered_boxes_list
    
def output_fn(prediction_output, content_type):
    print("Executing output_fn from inference.py ...")
    
    # prediction_output is already in the format we want
    return json.dumps(prediction_output)