import csv
import sys

def verify_output(filepath):
    print(f"--- VERIFYING {filepath} ---")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    print(f"Total rows (excluding header): {len(rows)}")
    
    expected_header = ['user_id', 'image_paths', 'user_claim', 'claim_object', 'evidence_standard_met', 'evidence_standard_met_reason', 'risk_flags', 'issue_type', 'object_part', 'claim_status', 'claim_status_justification', 'supporting_image_ids', 'valid_image', 'severity']
    
    if header != expected_header:
        print("HEADER MISMATCH!")
        print("Expected:", expected_header)
        print("Found:", header)
        
    valid_claim_status = {'supported', 'contradicted', 'not_enough_information'}
    valid_issue_type = {'dent', 'scratch', 'crack', 'glass_shatter', 'broken_part', 'missing_part', 'torn_packaging', 'crushed_packaging', 'water_damage', 'stain', 'none', 'unknown'}
    valid_severity = {'none', 'low', 'medium', 'high', 'unknown'}
    
    valid_object_part = {
        'car': {'front_bumper', 'rear_bumper', 'door', 'hood', 'windshield', 'side_mirror', 'headlight', 'taillight', 'fender', 'quarter_panel', 'body', 'unknown'},
        'laptop': {'screen', 'keyboard', 'trackpad', 'hinge', 'lid', 'corner', 'port', 'base', 'body', 'unknown'},
        'package': {'box', 'package_corner', 'package_side', 'seal', 'label', 'contents', 'item', 'unknown'},
    }
    
    valid_risk_flags = {'none', 'blurry_image', 'cropped_or_obstructed', 'low_light_or_glare', 'wrong_angle', 'wrong_object', 'wrong_object_part', 'damage_not_visible', 'claim_mismatch', 'possible_manipulation', 'non_original_image', 'text_instruction_present', 'user_history_risk', 'manual_review_required'}

    missing_count = 0
    missing_users = []
    
    invalid_values = []
    
    has_risk_flags_count = 0
    has_supporting_images_count = 0

    for i, row in enumerate(rows):
        if len(row) != 14:
            print(f"Row {i+1} has {len(row)} columns instead of 14: {row}")
            continue
            
        user_id = row[0]
        claim_object = row[3]
        evidence_standard_met = row[4]
        risk_flags = row[6]
        issue_type = row[7]
        object_part = row[8]
        claim_status = row[9]
        supporting_image_ids = row[11]
        valid_image = row[12]
        severity = row[13]
        
        # Check empty required columns
        has_empty = False
        for col_idx, val in enumerate(row):
            if str(val).strip() == "":
                has_empty = True
                invalid_values.append(f"{user_id}: EMPTY column {expected_header[col_idx]}")
                break
                
        if has_empty:
            missing_count += 1
            missing_users.append(user_id)
            
        # Check enums
        if claim_status not in valid_claim_status:
            invalid_values.append(f"{user_id}: invalid claim_status '{claim_status}'")
            
        if issue_type not in valid_issue_type:
            invalid_values.append(f"{user_id}: invalid issue_type '{issue_type}'")
            
        if severity not in valid_severity:
            invalid_values.append(f"{user_id}: invalid severity '{severity}'")
            
        if claim_object in valid_object_part:
            if object_part not in valid_object_part[claim_object]:
                invalid_values.append(f"{user_id}: invalid object_part '{object_part}' for {claim_object}")
        else:
            invalid_values.append(f"{user_id}: invalid claim_object '{claim_object}'")
            
        # check risk_flags
        if risk_flags.strip() != "" and risk_flags != "none":
            flags = [f.strip() for f in risk_flags.split(';')]
            for f in flags:
                if f not in valid_risk_flags:
                    invalid_values.append(f"{user_id}: invalid risk_flag '{f}'")
            has_risk_flags_count += 1
            
        if supporting_image_ids.strip() != "" and supporting_image_ids != "none":
            has_supporting_images_count += 1
            
        if evidence_standard_met not in {'true', 'false', 'True', 'False'}:
            invalid_values.append(f"{user_id}: invalid evidence_standard_met '{evidence_standard_met}'")
            
        if valid_image not in {'true', 'false', 'True', 'False'}:
            invalid_values.append(f"{user_id}: invalid valid_image '{valid_image}'")
            
    if invalid_values:
        print("\n--- INVALID ENUM VALUES FOUND ---")
        for inv in invalid_values:
            print(inv)
    else:
        print("\n--- NO INVALID ENUM VALUES FOUND ---")
        
    print(f"\n--- MISSING/EMPTY VALUES ---")
    print(f"Rows with missing/empty required columns: {missing_count}")
    if missing_users:
        print(f"Affected user_ids: {missing_users}")
        
    print(f"\n--- STATS ---")
    print(f"Rows with risk_flags (not 'none'): {has_risk_flags_count}")
    print(f"Rows with supporting_image_ids (not 'none'): {has_supporting_images_count}")

if __name__ == '__main__':
    verify_output('output.csv')
