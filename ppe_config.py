# PPE Detection Configuration
# Generated automatically by download_ppe_model.py

PPE_CLASSES = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle']

PPE_CLASS_DESCRIPTIONS = {
    'Hardhat': 'Worker wearing safety helmet',
    'Mask': 'Worker wearing face mask/respirator',
    'NO-Hardhat': 'Worker NOT wearing safety helmet',
    'NO-Mask': 'Worker NOT wearing face mask',
    'NO-Safety Vest': 'Worker NOT wearing safety vest',
    'Person': 'Person/Worker detected',
    'Safety Cone': 'Traffic/Safety cone',
    'Safety Vest': 'Worker wearing safety vest',
    'machinery': 'Construction machinery',
    'vehicle': 'Construction vehicle'
}

PPE_SAFETY_VIOLATIONS = ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']
PPE_SAFETY_COMPLIANCE = ['Hardhat', 'Mask', 'Safety Vest']

# Color coding for different PPE classes
PPE_COLORS = {
    'Hardhat': '#00FF00',        # Green - Safe
    'Mask': '#00FF00',           # Green - Safe
    'Safety Vest': '#00FF00',    # Green - Safe
    'NO-Hardhat': '#FF0000',     # Red - Violation
    'NO-Mask': '#FF0000',        # Red - Violation
    'NO-Safety Vest': '#FF0000', # Red - Violation
    'Person': '#FFFF00',         # Yellow - Neutral
    'Safety Cone': '#FFA500',    # Orange - Equipment
    'machinery': '#800080',      # Purple - Machinery
    'vehicle': '#0000FF'         # Blue - Vehicle
}
