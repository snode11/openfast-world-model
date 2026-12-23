! SPDX-License-Identifier: Apache-2.0
! Frozen periodic inflow on one y-z section, sampled in ground coordinates (SI).
module FAST_Farm_WorldModel_Wind
   use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
   use, intrinsic :: iso_fortran_env, only: int64, iostat_eor, iostat_end
   use FAST_Farm_WorldModel, only: wp
   implicit none
   private
   public :: WindSection, read_wind_section, sample, reverse_sample
   real(wp), parameter :: tol = 1.e-9_wp

   type WindSection
      private
      real(wp) :: speed, step, x0, dx, grid_dt, farm_step, duration, xmin, xmax
      real(wp) :: y0, ymax, dy, z0, zmax, dz
      integer :: first
      logical :: first_step_offset
      real(wp), allocatable :: wind(:,:,:,:) ! component, z, y, box time
   end type
contains
   subroutine read_wind_section(path, s, message)
      character(*), intent(in) :: path
      type(WindSection), intent(out) :: s
      character(*), intent(out) :: message
      integer :: unit, ios

      open(newunit=unit,file=path,status='old',action='read',iostat=ios)
      if (ios/=0) then
         message = 'cannot open wind section'
         return
      end if
      call read_table(unit,s,message)
      close(unit,iostat=ios)
      if (ios/=0) message = 'cannot close wind section'
      if (message/='' .and. allocated(s%wind)) deallocate(s%wind)
   end subroutine

   ! A short row must not consume fields from the next one. Exclude list-directed
   ! repeat counts, null fields and early termination before converting numbers.
   logical function record(unit, line, count)
      integer, intent(in) :: unit, count
      character(*), intent(out) :: line
      integer :: ios, n, i, fields
      logical :: space, previous
      character(*), parameter :: white = ' '//achar(9)//achar(13)

      record = .false.
      read(unit,'(a)',advance='no',size=n,iostat=ios) line
      if (ios/=iostat_eor) return
      if (verify(line(:n),'0123456789.EeDd+-'//white)/=0) return
      fields = 0
      previous = .true.
      do i=1,n
         space = index(white,line(i:i))>0
         if (previous .and. .not.space) fields = fields+1
         previous = space
      end do
      record = fields==count
   end function

   logical function uniform(grid)
      real(wp), intent(in) :: grid(:)
      real(wp) :: step
      uniform = .false.
      if (.not.all(ieee_is_finite(grid))) return
      step = grid(2)-grid(1)
      if (.not.ieee_is_finite(step) .or. step<=0) return
      uniform = all(abs((grid(2:)-grid(:size(grid)-1))/step-1)<=tol)
   end function

   subroutine read_table(unit, s, message)
      integer, intent(in) :: unit
      type(WindSection), intent(out) :: s
      character(*), intent(out) :: message
      character(512) :: header
      character(:), allocatable :: line
      integer :: ios, nt, ny, nz, offset, i, n, width
      integer(int64) :: bytes
      real(wp), allocatable :: y(:), z(:)

      message = 'invalid wind section header'
      read(unit,'(a)',advance='no',size=n,iostat=ios) header
      if (ios/=iostat_eor .or. header/='FASTFARM_WIND_SECTION_1') return
      message = 'invalid wind section counts or offset'
      if (.not.record(unit,header,5)) return
      read(header,*,iostat=ios) nt, ny, nz, s%first, offset
      if (ios/=0) return
      if (min(nt,ny,nz)<2 .or. offset<0 .or. offset>1) return
      s%first_step_offset = offset==1
      inquire(unit=unit,size=bytes,iostat=ios)
      if (ios/=0) return
      if (ny>huge(width)/nz/96 .or. int(ny,int64)*nz>bytes/nt/3) return
      width = 3*ny*nz

      message = 'invalid wind section speed, intervals or range'
      if (.not.record(unit,header,9)) return
      read(header,*,iostat=ios) s%speed, s%step, s%x0, s%dx, s%grid_dt, s%farm_step, s%duration, s%xmin, s%xmax
      if (ios/=0) return
      if (.not.all(ieee_is_finite([s%speed,s%step,s%x0,s%dx,s%grid_dt,s%farm_step,s%duration,s%xmin,s%xmax]))) return
      if (min(s%speed,s%step,s%dx,s%grid_dt,s%farm_step,s%duration)<=0 .or. s%xmin>=s%xmax) return
      if (max(abs(s%xmin-s%x0),abs(s%xmax-s%x0))/s%dx>=real(huge(0),wp)) return

      message = 'cannot allocate wind section'
      allocate(character(32*width)::line,stat=ios)
      if (ios/=0) return
      allocate(y(ny),z(nz),s%wind(3,nz,ny,nt),stat=ios)
      if (ios/=0) return
      message = 'invalid wind section y grid'
      if (.not.record(unit,line,ny)) return
      read(line,*,iostat=ios) y
      if (ios/=0) return
      if (.not.uniform(y)) return
      s%y0 = y(1)
      s%ymax = y(ny)
      s%dy = y(2)-y(1)
      message = 'invalid wind section z grid'
      if (.not.record(unit,line,nz)) return
      read(line,*,iostat=ios) z
      if (ios/=0) return
      if (.not.uniform(z)) return
      s%z0 = z(1)
      s%zmax = z(nz)
      s%dz = z(2)-z(1)

      message = 'invalid wind section row'
      do i=1,nt
         if (.not.record(unit,line,width)) return
         read(line,*,iostat=ios) s%wind(:,:,:,i)
         if (ios/=0) return
         if (.not.all(ieee_is_finite(s%wind(:,:,:,i)))) return
      end do
      message = 'extra wind section rows'
      read(unit,'(a)',advance='no',size=n,iostat=ios) header
      if (ios/=iostat_end) return
      message = ''
   end subroutine

   ! Right derivative at internal knots (within tol in index units), left at
   ! the last point. Values and slopes always use the same pair of neighbors.
   logical function cell(index, count, low, part)
      real(wp), intent(in) :: index
      integer, intent(in) :: count
      integer, intent(out) :: low
      real(wp), intent(out) :: part
      cell = ieee_is_finite(index) .and. index>=-tol .and. index<=count-1+tol
      if (.not.cell) return
      low = min(floor(index+tol)+1,count-1)
      part = index-(low-1)
   end function

   subroutine sample(s, time, position, wind, message, jacobian)
      type(WindSection), intent(in) :: s
      real(wp), intent(in) :: time, position(3)
      real(wp), intent(out) :: wind(3)
      character(*), intent(out) :: message
      real(wp), optional, intent(out) :: jacobian(3,3)
      real(wp) :: clock, t, x, n, m, wt, wx, wy, wz, delay, row, wr
      real(wp) :: plane(3,2,2), face(3,2), value(3,2), slope(3,2,2), weight(2)
      integer :: i, j, k, a, b

      message = 'wind section is not loaded'
      if (.not.allocated(s%wind)) return
      message = 'time outside wind section'
      if (.not.ieee_is_finite(time) .or. time<0 .or. time>s%duration) return
      clock = time
      if (s%first_step_offset .and. time<s%farm_step-1.e-6_wp) clock = time+s%farm_step
      t = clock/s%grid_dt+tol
      if (.not.ieee_is_finite(t)) return
      n = aint(t)
      wt = t-n
      message = 'x outside wind section'
      if (.not.ieee_is_finite(position(1)) .or. position(1)<s%xmin .or. position(1)>s%xmax) return
      x = (position(1)-s%x0)/s%dx
      m = min(floor(x+tol),ceiling((s%xmax-s%x0)/s%dx-tol)-1)
      wx = x-m
      message = 'y outside wind section'
      if (position(2)<s%y0 .or. position(2)>s%ymax) return
      if (.not.cell((position(2)-s%y0)/s%dy,size(s%wind,3),j,wy)) return
      message = 'z outside wind section'
      if (position(3)<s%z0 .or. position(3)>s%zmax) return
      if (.not.cell((position(3)-s%z0)/s%dz,size(s%wind,2),k,wz)) return

      ! Interpolate the four y-z corners in box time at each native time,
      ! then in native time. The clock conversion is outside both blends.
      message = 'delayed time outside wind section'
      weight = [1-wt,wt]
      do a=1,2
         delay = (s%x0+(m+(a-1))*s%dx)/s%speed
         plane = 0
         do b=1,2
            row = ((n+(b-1))*s%grid_dt-delay)/s%step-s%first
            if (.not.cell(row,size(s%wind,4),i,wr)) return
            plane = plane+weight(b)*((1-wr)*s%wind(:,k:k+1,j:j+1,i)+wr*s%wind(:,k:k+1,j:j+1,i+1))
         end do
         face = (1-wz)*plane(:,1,:)+wz*plane(:,2,:)
         value(:,a) = (1-wy)*face(:,1)+wy*face(:,2)
         if (present(jacobian)) then
            slope(:,1,a) = (face(:,2)-face(:,1))/s%dy
            slope(:,2,a) = ((1-wy)*(plane(:,2,1)-plane(:,1,1))+wy*(plane(:,2,2)-plane(:,1,2)))/s%dz
         end if
      end do
      wind = (1-wx)*value(:,1)+wx*value(:,2)
      if (present(jacobian)) then
         ! Plane delays are constant inside the x cell. Only the weights vary.
         jacobian(:,1) = (value(:,2)-value(:,1))/s%dx
         jacobian(:,2:3) = (1-wx)*slope(:,:,1)+wx*slope(:,:,2)
      end if
      message = ''
   end subroutine

   subroutine reverse_sample(s, time, position, wind_bar, position_bar, message)
      type(WindSection), intent(in) :: s
      real(wp), intent(in) :: time, position(3), wind_bar(3)
      real(wp), intent(out) :: position_bar(3)
      character(*), intent(out) :: message
      real(wp) :: wind(3), jacobian(3,3)
      call sample(s,time,position,wind,message,jacobian)
      if (message/='') return
      position_bar = matmul(transpose(jacobian),wind_bar)
   end subroutine
end module
