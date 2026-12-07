#!/usr/bin/env python3
"""
Ubuntu Terminal Cheat Sheet Generator
Creates a 3840x2160 PNG cheat sheet with common commands, tips, and flags
"""

from PIL import Image, ImageDraw, ImageFont
import textwrap

# Image dimensions
WIDTH = 3840
HEIGHT = 2160
BG_COLOR = (0, 0, 0)  # Black background
SECTION_COLOR = (25, 50, 100)  # Navy blue
CORNER_RADIUS = 20

# Color palette
BRIGHT_COLORS = {
    'title': (100, 200, 255),      # Bright blue
    'command': (100, 255, 150),    # Bright green
    'flag': (255, 200, 100),       # Bright orange
    'tip': (200, 180, 255),        # Bright purple
    'text': (220, 220, 220),       # Light gray
}

# Update section color to darker blue
SECTION_COLOR = (8, 15, 35)  # Even darker blue

# Sections with commands and tips
SECTIONS = [
    {
        'title': 'FILE SYSTEM',
        'items': [
            ('ls -la', 'List all files with details'),
            ('ls -lhS', 'List by size, human readable'),
            ('cat <file>', 'Display file contents'),
            ('touch <file>', 'Create empty file or update timestamp'),
            ('mkdir -p <path>', 'Create directory tree'),
            ('rm -rf <dir>', 'Remove directory recursively'),
            ('cp -r <src> <dst>', 'Copy directory recursively'),
            ('mv <src> <dst>', 'Move/rename file or directory'),
            ('find . -name <pattern>', 'Find files by name or pattern'),
            ('locate <file>', 'Find file (uses indexed database)'),
            ('which <command>', 'Show command path'),
            ('whereis <command>', 'Find command, source, manual'),
            ('file <file>', 'Determine file type'),
            ('stat <file>', 'Show detailed file information'),
        ]
    },
    {
        'title': 'DISK & STORAGE',
        'items': [
            ('du -h', 'Show directory sizes (human readable)'),
            ('du -sh <dir>', 'Total size of directory'),
            ('du -sh *', 'Size of all items in current dir'),
            ('df -h', 'Show disk space usage by partition'),
            ('df -i', 'Show inode usage'),
            ('fstrim /', 'Trim unused blocks (SSD optimization)'),
            ('lsblk', 'List block devices and partitions'),
            ('lsusb', 'List USB devices'),
            ('fdisk -l', 'List disk partitions'),
            ('mount | column -t', 'Show mounted filesystems formatted'),
            ('free -h', 'Show memory usage (human readable)'),
            ('free -m', 'Show memory in megabytes'),
        ]
    },
    {
        'title': 'PROCESS & SYSTEM',
        'items': [
            ('ps aux', 'List all running processes'),
            ('ps aux | grep <name>', 'Find process by name'),
            ('top', 'Real-time process monitor'),
            ('htop', 'Better process monitor (colorized)'),
            ('kill <PID>', 'Terminate process by ID'),
            ('kill -9 <PID>', 'Force kill process'),
            ('killall <name>', 'Kill all processes by name'),
            ('pgrep <name>', 'Find process ID by name'),
            ('jobs', 'Show background jobs in shell'),
            ('bg', 'Resume job in background'),
            ('fg', 'Bring job to foreground'),
            ('nohup <cmd> &', 'Run command immune to hangups'),
        ]
    },
    {
        'title': 'TEXT & FILE SEARCH',
        'items': [
            ('grep <pattern> <file>', 'Search for pattern in file'),
            ('grep -r <pattern> .', 'Recursive search in directory'),
            ('grep -i <pattern> <file>', 'Case-insensitive search'),
            ('grep -v <pattern> <file>', 'Invert match (exclude pattern)'),
            ('grep -n <pattern> <file>', 'Show line numbers'),
            ('sed -i \'s/old/new/g\' <file>', 'Replace text in file'),
            ('awk \'{print $1}\' <file>', 'Print first column'),
            ('cut -d: -f1 <file>', 'Extract column by delimiter'),
            ('sort <file>', 'Sort lines'),
            ('sort -u <file>', 'Sort unique lines'),
            ('uniq <file>', 'Remove duplicate lines'),
            ('wc -l <file>', 'Count lines in file'),
        ]
    },
    {
        'title': 'PERMISSIONS & OWNERSHIP',
        'items': [
            ('chmod 755 <file>', 'Set permissions (rwxr-xr-x)'),
            ('chmod +x <file>', 'Make file executable'),
            ('chmod -R 755 <dir>', 'Set permissions recursively'),
            ('chown user <file>', 'Change owner'),
            ('chown user:group <file>', 'Change owner and group'),
            ('chown -R user:group <dir>', 'Recursive ownership change'),
            ('umask 022', 'Set default permissions mask'),
            ('sudo -l', 'Show sudo privileges'),
            ('sudo <command>', 'Run command as root'),
            ('sudo -s', 'Start root shell'),
        ]
    },
    {
        'title': 'ARCHIVES & COMPRESSION',
        'items': [
            ('tar -czf <file.tar.gz> <dir>', 'Create gzip tar archive'),
            ('tar -xzf <file.tar.gz>', 'Extract tar.gz'),
            ('tar -tf <file.tar.gz>', 'List tar contents'),
            ('tar -xzf <file> -C <dir>', 'Extract to specific directory'),
            ('zip -r <file.zip> <dir>', 'Create zip archive'),
            ('unzip <file.zip>', 'Extract zip'),
            ('unzip -l <file.zip>', 'List zip contents'),
            ('gzip <file>', 'Compress with gzip'),
            ('gunzip <file.gz>', 'Decompress gzip'),
            ('bzip2 <file>', 'Compress with bzip2'),
            ('bunzip2 <file.bz2>', 'Decompress bzip2'),
        ]
    },
    {
        'title': 'NETWORKING',
        'items': [
            ('ping <host>', 'Test connectivity to host'),
            ('ping -c 4 <host>', 'Send 4 pings then stop'),
            ('ifconfig', 'Show network interfaces'),
            ('ip addr show', 'Show IP addresses'),
            ('ip route show', 'Show routing table'),
            ('netstat -tuln', 'List listening ports'),
            ('ss -tuln', 'Show sockets (modern alternative)'),
            ('wget <url>', 'Download file from URL'),
            ('curl <url>', 'Fetch and display URL content'),
            ('curl -O <url>', 'Download file, keeping name'),
            ('curl -I <url>', 'Show headers only'),
            ('scp <user@host:file> <local>', 'Copy file via SSH'),
        ]
    },
    {
        'title': 'PACKAGE MANAGEMENT',
        'items': [
            ('apt update', 'Update package lists'),
            ('apt upgrade', 'Upgrade installed packages'),
            ('apt install <pkg>', 'Install package'),
            ('apt remove <pkg>', 'Remove package'),
            ('apt purge <pkg>', 'Remove package and config'),
            ('apt search <keyword>', 'Search for packages'),
            ('apt show <pkg>', 'Show package details'),
            ('dpkg -l', 'List installed packages'),
            ('dpkg -l | grep <pkg>', 'Find specific package'),
            ('dpkg -i <file.deb>', 'Install deb file'),
            ('apt autoremove', 'Remove unused packages'),
        ]
    },
    {
        'title': 'USERS & GROUPS',
        'items': [
            ('whoami', 'Show current user'),
            ('who', 'Show logged in users'),
            ('id', 'Show user and group IDs'),
            ('useradd <user>', 'Create user account'),
            ('userdel <user>', 'Delete user account'),
            ('passwd <user>', 'Change user password'),
            ('groupadd <group>', 'Create group'),
            ('usermod -aG <group> <user>', 'Add user to group'),
            ('groups <user>', 'Show user group memberships'),
            ('lastlog', 'Show last login for each user'),
            ('last', 'Show login history'),
        ]
    },
    {
        'title': 'DATE, TIME & SCHEDULING',
        'items': [
            ('date', 'Show current date and time'),
            ('date +"%Y-%m-%d"', 'Show custom format date'),
            ('timedatectl', 'Show timezone settings'),
            ('timedatectl set-timezone <tz>', 'Change timezone'),
            ('crontab -e', 'Edit user cron jobs'),
            ('crontab -l', 'List cron jobs'),
            ('at <time>', 'Schedule one-time task'),
            ('atq', 'List scheduled tasks'),
            ('sleep <seconds>', 'Wait for specified seconds'),
            ('timeout <sec> <cmd>', 'Run command with timeout'),
        ]
    },
    {
        'title': 'SYSTEM INFO & LOGS',
        'items': [
            ('uname -a', 'Show system information'),
            ('hostnamectl', 'Show hostname/OS info'),
            ('lsb_release -a', 'Show Linux distribution info'),
            ('cat /proc/cpuinfo', 'Show CPU information'),
            ('cat /proc/meminfo', 'Show memory information'),
            ('dmesg', 'Show kernel/boot messages'),
            ('journalctl', 'Show systemd journal logs'),
            ('journalctl -f', 'Follow journalctl output'),
            ('tail -f <logfile>', 'Follow log file updates'),
            ('systemctl status <service>', 'Show service status'),
            ('systemctl restart <service>', 'Restart service'),
        ]
    },
]

def draw_rounded_rect(draw, xy, fill, outline, width=2, radius=20):
    """Draw a rounded rectangle using PIL's built-in rounded_rectangle"""
    # Use PIL's native rounded_rectangle for clean output
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)

def create_cheatsheet():
    """Create the cheat sheet image"""
    
    # Create image
    img = Image.new('RGB', (WIDTH, HEIGHT), color=BG_COLOR)
    draw = ImageDraw.Draw(img)
    
    # Try to load fonts, fall back to default if not available
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
        cmd_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 24)
        text_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    except:
        title_font = ImageFont.load_default()
        cmd_font = ImageFont.load_default()
        text_font = ImageFont.load_default()
    
    # Layout parameters
    columns = 3
    column_width = int((WIDTH // columns) * 0.6)  # 60% of original width
    total_content_width = column_width * columns
    content_start_x = WIDTH - total_content_width  # Right-align content
    row_height = HEIGHT // 4  # Approximate height for sections
    
    # Calculate positions
    sections_per_column = (len(SECTIONS) + columns - 1) // columns
    
    # Draw sections
    section_idx = 0
    for col in range(columns):
        x_offset = content_start_x + (col * column_width)
        y_offset = 70  # Shifted down 50px for top bar
        
        for row in range(sections_per_column):
            if section_idx >= len(SECTIONS):
                break
            
            section = SECTIONS[section_idx]
            section_idx += 1
            
            # Measure content height
            content_lines = []
            for cmd, tip in section['items']:
                content_lines.append(f"{cmd}: {tip}")
            
            # Calculate height needed
            line_height = 32
            padding = 20
            title_height = 50
            title_gap = 20  # Gap above subtitle
            estimated_height = title_gap + title_height + (len(content_lines) * line_height) + padding * 2
            
            # Check if we need to go to next column
            if y_offset + estimated_height > HEIGHT - 50:
                break
            
            # Draw rounded rectangle background with more separation
            rect_x1 = x_offset + 25
            rect_y1 = y_offset
            rect_x2 = x_offset + column_width - 25
            rect_y2 = y_offset + estimated_height
            
            draw_rounded_rect(
                draw,
                (rect_x1, rect_y1, rect_x2, rect_y2),
                fill=SECTION_COLOR,
                outline=(100, 150, 200),
                width=2,
                radius=CORNER_RADIUS
            )
            
            # Draw section title
            title_y = y_offset + padding + title_gap
            draw.text(
                (rect_x1 + padding, title_y),
                section['title'],
                fill=BRIGHT_COLORS['title'],
                font=title_font
            )
            
            # Draw commands
            current_y = title_y + title_height
            text_x = rect_x1 + padding + 10
            
            for cmd, tip in section['items']:
                # Draw command in bright green
                draw.text((text_x, current_y), cmd, fill=BRIGHT_COLORS['command'], font=cmd_font)
                
                # Find where command ends and draw tip after
                cmd_bbox = draw.textbbox((0, 0), cmd, font=cmd_font)
                cmd_width = cmd_bbox[2] - cmd_bbox[0]
                tip_x = text_x + cmd_width + 15
                
                # Wrap tip if too long
                max_tip_width = rect_x2 - tip_x - padding
                wrapped_tip = ""
                remaining_tip = tip
                
                # Simple text wrapping
                words = tip.split()
                for word in words:
                    test_text = wrapped_tip + (" " if wrapped_tip else "") + word
                    test_bbox = draw.textbbox((0, 0), test_text, font=text_font)
                    if test_bbox[2] - test_bbox[0] > max_tip_width:
                        if wrapped_tip:
                            break
                    wrapped_tip = test_text
                
                draw.text((tip_x, current_y), wrapped_tip, fill=BRIGHT_COLORS['tip'], font=text_font)
                
                current_y += line_height
            
            y_offset = rect_y2 + 40
    
    # Draw footer
    footer = "Press Ctrl+C to interrupt | Ctrl+D to exit shell | Tab for autocompletion"
    footer_bbox = draw.textbbox((0, 0), footer, font=text_font)
    footer_width = footer_bbox[2] - footer_bbox[0]
    footer_x = (WIDTH - footer_width) // 2
    draw.text((footer_x, HEIGHT - 50), footer, fill=BRIGHT_COLORS['text'], font=text_font)
    output_path = '/home/rich/MyCoding/ubuntu_terminal_cheatsheet.png'
    img.save(output_path, 'PNG')
    print(f"Cheat sheet created: {output_path}")
    print(f"Image dimensions: {WIDTH}x{HEIGHT}")

if __name__ == "__main__":
    create_cheatsheet()
